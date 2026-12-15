/* -*-  Mode: C++; c-file-style: "gnu"; indent-tabs-mode:nil; -*- */
//
// slicing-sim.cc  -  3-gNB 5G NR network-slicing data plane (Phase 1 of the RL project)
//
//   1a  handover      -> handover-manager.h   (direct RRC traces + scripted A3-style trigger)
//   1b  KPI hooks     -> slice-kpi-collector.h (100 ms windows, per slice / gNB / UE)
//   1c  traffic phases-> traffic-phases.h      (4-phase 50 s episode, Table 5.3)
//   1d  WPF scheduler -> nr-mac-scheduler-wpf.* + slice-control.h (weights at run time,
//                        shared symbol budget --shareBudget => zero-sum trade-off, decision D1)
//
// Episode timeline:  [0, appStart)  attach + warm-up
//                    [appStart, appStart+episodeLen)  the 50 s RL episode (500 steps of 100 ms)
//
#include "handover-manager.h"
#include "nr-mac-scheduler-wpf.h"
#include "cqi-predictor.h"
#include "cqi-trace.h"
#include "ris-model.h"
#include "slice-control.h"
#include "slice-gym-env.h"
#include "slice-kpi-collector.h"
#include "traffic-phases.h"

#include "ns3/antenna-module.h"
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/nr-module.h"
#include "ns3/nr-point-to-point-epc-helper.h"
#include "ns3/point-to-point-module.h"

#include <algorithm>
#include <cstdlib>
#include <array>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <vector>

#include "ns3/lte-radio-bearer-info.h"
#include "ns3/lte-rlc-um.h"
#include "ns3/lte-ue-rrc.h"
#include "ns3/sfnsf.h"

using namespace ns3;
using namespace slicing;

NS_LOG_COMPONENT_DEFINE("SlicingSimulation");

// ============================================================
// NETWORK BANDWIDTH ANALYSIS (documented here for reference)
// ============================================================
// Band 0 - uRLLC: 6.0 GHz, 100 MHz, mu=3 (120 kHz SCS)   peak ~1.5 Gbps / gNB
// Band 1 - eMBB : 3.5 GHz, 100 MHz, mu=1 ( 30 kHz SCS)   peak ~2.5 Gbps / gNB
// Band 2 - mMTC : 700 MHz,  10 MHz, mu=0 ( 15 kHz SCS)   peak ~50 Mbps  / gNB
// Backhaul 100 Gb/s (not a bottleneck); X2 10 Gbps / 0.5 ms.
//
// SHARED BUDGET (decision D1): each gNB DU may schedule at most `shareBudget` BWPs' worth of DL
// symbols per slot in total. The agent's slice weights split that budget, so giving one slice
// more symbols takes them from the others.
// ============================================================

// ----------------------------------------------------------------------------
// PRB utilisation from the gNB PHY slot statistics ("SlotDataStats", fired at the start of
// every slot, empty ones included). Signature checked against contrib/nr/model/nr-gnb-phy.h.
// usedReg = RBs x symbols carrying data, availableRb x availableSym = the slot's data area.
// ----------------------------------------------------------------------------
static void
PrbTrace(SliceKpiCollector* kpi,
         uint32_t gnb,
         uint32_t slice,
         const SfnSf& sfn,
         uint32_t scheduledUe,
         uint32_t usedReg,
         uint32_t usedSym,
         uint32_t availableRb,
         uint32_t availableSym,
         uint16_t bwpId,
         uint16_t cellId)
{
    kpi->NotifyPrb(gnb, slice, usedReg, static_cast<double>(availableRb) * availableSym);
}

int
main(int argc, char* argv[])
{
    // ---------------- command line ----------------
    uint32_t nUe = 18;               // total UEs, shared across the 3 gNBs
    double episodeLen = 50.0;        // RL episode length [s]
    double appStart = 1.0;           // traffic + episode start [s]
    uint32_t windowMs = 100;         // KPI step / agent decision interval [ms]
    std::string hoMode = "scripted"; // scripted (A3 detect-only) | rrc (real HO: crashes) | off
    double hoHyst = 3.0;             // dB  (A3-style hysteresis on the RSRP proxy)
    double hoTttMs = 100.0;          // ms  (time-to-trigger)
    double hoDwell = 1.0;            // s   (min time between two handovers of one UE)
    double hoPlExp = 3.5;            // path-loss exponent of the RSRP proxy
    bool trafficPhases = true;       // 4-phase schedule (Table 5.3) vs. constant baseline
    double loadScale = 1.0;          // multiplies every traffic rate
    double urllcScale = 1.0;         // per-slice rate multipliers (calibration, on top of loadScale)
    double embbScale = 1.0;
    double mmtcScale = 1.0;
    double shareBudget = 1.5;        // shared DL symbol budget per gNB, in BWP-equivalents
    std::string uePlacement = "cell"; // cell: UE u served by gNB u%3, moves in a disc around it
                                      // area: uniform over the whole 500x500 m area (old)
    double cellRadius = 120.0;       // [m] disc radius for uePlacement=cell
    double phaseCycleS = 0.0;        // repeat the traffic phases every N s (0 = once; Non-RT: 50)
    std::string phaseSpec;           // custom phase table "start:urllcMs:embbMbps:mmtcMs/..." (empty = Table 5.3)
    bool ris = false;                // Tier 2 RIS gain model (ris-model.h); off = no RIS effect
    bool cqiPred = false;            // CQI prediction in the gNB scheduler (sim/cqi-predictor.h)
    std::string cqiModel;            // model.txt of ai.cqi.train_cqi --features gnb (or env CQI_MODEL)
    double cqiMargin = 0.0;          // CQI used = round(prediction - margin)
    uint32_t cqiHorizon = 0;         // model output index (0 = 5 ms ahead)
    bool cqiTrace = false;           // CQI dataset: <prefix>-tb.csv, <prefix>-cqi-report.csv
    double ueSpeedMin = 1.0;         // [m/s] random-waypoint speed range of the UEs
    double ueSpeedMax = 5.0;
    double chanUpdateMs = 0.0;       // 3GPP channel + LOS/NLOS refresh period (0 = ns-3 default: never)
    double risMaxGainDb = 6.0;       // gain of a perfectly aligned panel
    // UE-side (DL receiver) RLC UM t-Reordering per slice. ns-3's LTE default is 100 ms: a single
    // lost HARQ block then holds every later uRLLC packet for up to 100 ms (p99 ~ 150-190 ms
    // even without contention). NR RLC UM has no reordering (TS 38.322, only t-Reassembly,
    // configured per bearer), so a short value for uRLLC is the NR-like setting. eMBB keeps a
    // longer one because its HARQ retransmissions (numerology 1) take several ms.
    double rlcReorderUrllcMs = 1.0;
    double rlcReorderEmbbMs = 50.0;
    double rlcReorderMmtcMs = 20.0;
    // DL BLER target of the uRLLC BWP's link adaptation (needs the TargetBler patch of NrAmc).
    // 5G-LENA uses 10 % everywhere; every uRLLC HARQ retransmission costs > 1 ms, so the p99
    // delay cannot meet 1 ms at 10 % BLER. eMBB and mMTC keep 10 %.
    double urllcBler = 0.01;
    // --- standards-alignment options (defaults = the original behaviour) ---
    bool fixTxBytes = false;        // count the 12 B SeqTs header in the offered load (tput KPI fix)
    std::string dlErrorModel;       // e.g. ns3::NrEesmIrT2 (256-QAM, NR MCS table 2); empty = LTE MI model
    uint32_t urllcN1 = 2;           // uRLLC BWP: PDSCH -> HARQ-ACK delay [slots] (5G-LENA default 2)
    uint32_t urllcN2 = 2;           // uRLLC BWP: PDCCH -> PUSCH delay [slots]
    double tbDecodeUs = 100.0;      // TB decode latency at gNB and UE, uRLLC BWP [us] (default 100)
    double attackTime = -1.0;        // [s, episode-relative] adversarial mMTC injection (<0 off)
    double attackFrac = 0.5;         // fraction of UEs whose mMTC flow misbehaves
    double attackMult = 100.0;       // rate multiplier of the misbehaving mMTC flows
    uint32_t openGymPort = 0;        // >0: run as ns3-gym environment on this port
    uint32_t startMcsDl = 6;         // DL MCS used until the first CQI arrives (see note below)
    bool prbTrace = true;            // real PRB utilisation from the PHY (false = tput proxy)
    uint32_t rlcBufBytes = 262144;   // RLC UM tx buffer per bearer; overflow = real packet drop
    double slaUrllcMs = 1.0;         // p99 delay budgets for the normalised delay KPI
    double slaEmbbMs = 300.0;
    double slaMmtcMs = 60.0;
    bool weightTest = false;  // eMBB share 25 % between +10 s and +20 s (checks that weights work)
    bool flowmon = false;     // legacy FlowMonitor end-of-run CSVs (slow)
    uint32_t printEvery = 50; // console KPI line every N steps (0 = off)
    bool verbose = false;
    bool pcap = false;
    bool nrTraces = false; // 5G-LENA PHY/MAC trace files (RxPacketTrace*, DlMacStats ...)
    uint32_t seed = 42;
    uint32_t run = 1;
    std::string prefix = "major";

    CommandLine cmd(__FILE__);
    cmd.AddValue("nUe", "Total UEs (shared across 3 gNBs)", nUe);
    cmd.AddValue("episodeLen", "RL episode length in seconds", episodeLen);
    cmd.AddValue("appStart", "Traffic/episode start time in seconds", appStart);
    cmd.AddValue("windowMs", "KPI window = agent step in ms", windowMs);
    cmd.AddValue("hoMode",
                 "scripted = A3 detect-only (5G-LENA has no NR handover) | rrc = request real "
                 "RRC handover (segfaults on unpatched 5G-LENA) | off",
                 hoMode);
    cmd.AddValue("hoHyst", "A3-style hysteresis in dB", hoHyst);
    cmd.AddValue("hoTttMs", "A3-style time-to-trigger in ms", hoTttMs);
    cmd.AddValue("hoDwell", "Minimum seconds between two handovers of a UE", hoDwell);
    cmd.AddValue("hoPlExp", "Path-loss exponent of the RSRP proxy", hoPlExp);
    cmd.AddValue("trafficPhases", "Enable the 4-phase traffic schedule", trafficPhases);
    cmd.AddValue("phaseCycleS", "Repeat the traffic phases every N s (0 = play once)", phaseCycleS);
    cmd.AddValue("phaseSpec",
                 "Custom phase table start:urllcIntervalMs:embbMbps:mmtcIntervalMs, phases separated by '/'",
                 phaseSpec);
    cmd.AddValue("ris", "Enable the RIS gain model (2 panels per gNB, beam = agent action)", ris);
    cmd.AddValue("cqiPred", "Replace reported DL CQI by the LSTM prediction (needs cqiModel or env CQI_MODEL)", cqiPred);
    cmd.AddValue("cqiModel", "CQI model.txt (no spaces; else use env CQI_MODEL)", cqiModel);
    cmd.AddValue("cqiMargin", "Back-off subtracted from the predicted CQI", cqiMargin);
    cmd.AddValue("cqiHorizon", "Prediction horizon index of the model (0 = first)", cqiHorizon);
    cmd.AddValue("cqiTrace", "Write the CQI dataset (<prefix>-tb.csv, <prefix>-cqi-report.csv)", cqiTrace);
    cmd.AddValue("ueSpeedMin", "Minimum UE speed [m/s]", ueSpeedMin);
    cmd.AddValue("ueSpeedMax", "Maximum UE speed [m/s]", ueSpeedMax);
    cmd.AddValue("chanUpdateMs", "3GPP channel/condition update period [ms] (0 = never)", chanUpdateMs);
    cmd.AddValue("risMaxGainDb", "RIS gain of a perfectly aligned panel [dB]", risMaxGainDb);
    cmd.AddValue("loadScale", "Global traffic rate multiplier", loadScale);
    cmd.AddValue("urllcScale", "uRLLC rate multiplier (on top of loadScale)", urllcScale);
    cmd.AddValue("embbScale", "eMBB rate multiplier (on top of loadScale)", embbScale);
    cmd.AddValue("mmtcScale", "mMTC rate multiplier (on top of loadScale)", mmtcScale);
    cmd.AddValue("uePlacement", "cell (UE u near gNB u%3) | area (uniform over 500x500 m)", uePlacement);
    cmd.AddValue("cellRadius", "Disc radius around the gNB for uePlacement=cell [m]", cellRadius);
    cmd.AddValue("attackTime", "Adversarial mMTC start [s after episode start], <0 = off", attackTime);
    cmd.AddValue("attackFrac", "Fraction of UEs with a misbehaving mMTC flow", attackFrac);
    cmd.AddValue("attackMult", "Rate multiplier of the misbehaving mMTC flows", attackMult);
    cmd.AddValue("openGymPort", "ns3-gym port (0 = no RL agent, static equal weights)", openGymPort);
    cmd.AddValue("shareBudget",
                 "Shared DL symbol budget per gNB in BWP-equivalents (0.1-3; 3 = no trade-off)",
                 shareBudget);
    cmd.AddValue("prbTrace", "PRB utilisation from the PHY slot trace (else tput proxy)", prbTrace);
    cmd.AddValue("rlcBufBytes", "RLC UM tx buffer per bearer in bytes (overflow = drop)", rlcBufBytes);
    cmd.AddValue("rlcReorderUrllcMs", "UE RLC UM t-Reordering for uRLLC [ms] (<=0: ns-3 default)", rlcReorderUrllcMs);
    cmd.AddValue("rlcReorderEmbbMs", "UE RLC UM t-Reordering for eMBB [ms] (<=0: ns-3 default)", rlcReorderEmbbMs);
    cmd.AddValue("rlcReorderMmtcMs", "UE RLC UM t-Reordering for mMTC [ms] (<=0: ns-3 default)", rlcReorderMmtcMs);
    cmd.AddValue("urllcBler", "DL BLER target of the uRLLC BWP link adaptation (5G-LENA: 0.1)", urllcBler);
    cmd.AddValue("fixTxBytes", "Count the 12 B SeqTs header in the offered load (fixes tputNorm > 1)", fixTxBytes);
    cmd.AddValue("dlErrorModel", "DL error model TypeId, e.g. ns3::NrEesmIrT2 (256-QAM); empty = default", dlErrorModel);
    cmd.AddValue("urllcN1", "uRLLC BWP N1 delay (PDSCH -> HARQ-ACK) [slots]", urllcN1);
    cmd.AddValue("urllcN2", "uRLLC BWP N2 delay (PDCCH -> PUSCH) [slots]", urllcN2);
    cmd.AddValue("tbDecodeUs", "TB decode latency on the uRLLC BWP, gNB and UE [us]", tbDecodeUs);
    cmd.AddValue("slaUrllcMs", "uRLLC p99 delay budget [ms]", slaUrllcMs);
    cmd.AddValue("slaEmbbMs", "eMBB p99 delay budget [ms]", slaEmbbMs);
    cmd.AddValue("slaMmtcMs", "mMTC p99 delay budget [ms]", slaMmtcMs);
    cmd.AddValue("startMcsDl", "DL MCS used before the first CQI report (5G-LENA default 0)", startMcsDl);
    cmd.AddValue("weightTest", "Throttle eMBB share between +10 s and +20 s", weightTest);
    cmd.AddValue("flowmon", "Also write legacy FlowMonitor CSVs", flowmon);
    cmd.AddValue("printEvery", "Print a KPI line every N steps", printEvery);
    cmd.AddValue("verbose", "Enable NS_LOG", verbose);
    cmd.AddValue("pcap", "Enable PCAP traces on P2P links", pcap);
    cmd.AddValue("nrTraces", "Enable 5G-LENA PHY/MAC trace files", nrTraces);
    cmd.AddValue("seed", "RngSeedManager seed", seed);
    cmd.AddValue("run", "RngSeedManager run number (independent streams)", run);
    cmd.AddValue("prefix", "Output file prefix", prefix);
    cmd.Parse(argc, argv);

    RngSeedManager::SetSeed(seed);
    RngSeedManager::SetRun(run);

    const uint32_t nSteps = static_cast<uint32_t>(std::lround(episodeLen * 1000.0 / windowMs));
    // gym mode: one extra window whose KPIs are the observation returned by reset()
    const bool gym = openGymPort > 0;
    const uint32_t nWindows = gym ? nSteps + 1 : nSteps;
    const double simTime = appStart + nWindows * windowMs / 1000.0;
    const uint32_t nGnb = 3;

    if (verbose)
    {
        LogComponentEnable("SlicingSimulation", LOG_LEVEL_ALL);
        LogComponentEnable("UdpClient", LOG_LEVEL_INFO);
        LogComponentEnable("UdpServer", LOG_LEVEL_INFO);
    }

    Config::SetDefault("ns3::LteEnbRrc::SrsPeriodicity", UintegerValue(320));
    // Finite RLC buffer: under overload packets are really dropped instead of queueing forever
    // (with 999999999 B the "drop" KPI only ever measured lateness).
    Config::SetDefault("ns3::LteRlcUm::MaxTxBufferSize", UintegerValue(rlcBufBytes));
    // NOTE: the former ns3::A3RsrpHandoverAlgorithm defaults were removed on purpose:
    // they configure an LTE-only algorithm that is not installed on NR gNBs. The A3-style
    // trigger is now implemented in handover-manager.h and configured with --hoHyst/--hoTttMs.

    // ==========================================
    // Node creation
    // ==========================================
    NS_ABORT_MSG_IF(ueSpeedMin < 0.0 || ueSpeedMax < ueSpeedMin, "bad --ueSpeedMin/--ueSpeedMax");
    const std::string speedRv = "ns3::UniformRandomVariable[Min=" + std::to_string(ueSpeedMin) +
                                "|Max=" + std::to_string(std::max(ueSpeedMax, ueSpeedMin + 1e-3)) + "]";
    if (chanUpdateMs > 0.0)
    {
        Config::SetDefault("ns3::ThreeGppChannelModel::UpdatePeriod", TimeValue(MilliSeconds(chanUpdateMs)));
        Config::SetDefault("ns3::ThreeGppChannelConditionModel::UpdatePeriod", TimeValue(MilliSeconds(chanUpdateMs)));
    }

    NodeContainer gnbNodes;
    gnbNodes.Create(nGnb);
    NodeContainer ueNodes;
    ueNodes.Create(nUe);
    NodeContainer remoteHostContainer;
    remoteHostContainer.Create(1);
    Ptr<Node> remoteHost = remoteHostContainer.Get(0);

    // ==========================================
    // Topology (3-gNB Urban Macro)
    // ==========================================
    Ptr<ListPositionAllocator> gnbPositionAlloc = CreateObject<ListPositionAllocator>();
    gnbPositionAlloc->Add(Vector(100.0, 75.0, 25.0));  // gNB-0
    gnbPositionAlloc->Add(Vector(400.0, 75.0, 25.0));  // gNB-1
    gnbPositionAlloc->Add(Vector(250.0, 333.0, 25.0)); // gNB-2

    MobilityHelper gnbMobility;
    gnbMobility.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    gnbMobility.SetPositionAllocator(gnbPositionAlloc);
    gnbMobility.Install(gnbNodes);

    if (uePlacement == "area")
    {
        Ptr<RandomBoxPositionAllocator> uePositionAlloc =
            CreateObject<RandomBoxPositionAllocator>();
        uePositionAlloc->SetAttribute("X",
                                      StringValue("ns3::UniformRandomVariable[Min=0.0|Max=500.0]"));
        uePositionAlloc->SetAttribute("Y",
                                      StringValue("ns3::UniformRandomVariable[Min=0.0|Max=500.0]"));
        uePositionAlloc->SetAttribute("Z",
                                      StringValue("ns3::ConstantRandomVariable[Constant=1.5]"));
        MobilityHelper ueMobility;
        ueMobility.SetMobilityModel("ns3::RandomWaypointMobilityModel",
                                    "Speed",
                                    StringValue(speedRv),
                                    "Pause",
                                    StringValue("ns3::UniformRandomVariable[Min=1.0|Max=5.0]"),
                                    "PositionAllocator",
                                    PointerValue(uePositionAlloc));
        ueMobility.SetPositionAllocator(uePositionAlloc);
        ueMobility.Install(ueNodes);
    }
    else
    {
        // Balanced: UE u belongs to gNB u % 3 and walks (random waypoint) inside a disc of
        // radius cellRadius around it. 5G-LENA has no NR handover, so keeping UEs near their
        // serving gNB avoids UEs drifting into another cell while still attached to the old one.
        NS_ABORT_MSG_IF(uePlacement != "cell", "--uePlacement must be cell or area");
        for (uint32_t g = 0; g < nGnb; ++g)
        {
            const Vector c = gnbNodes.Get(g)->GetObject<MobilityModel>()->GetPosition();
            Ptr<UniformDiscPositionAllocator> disc = CreateObject<UniformDiscPositionAllocator>();
            disc->SetX(c.x);
            disc->SetY(c.y);
            disc->SetZ(1.5);
            disc->SetRho(cellRadius);
            NodeContainer mine;
            for (uint32_t u = g; u < nUe; u += nGnb)
            {
                mine.Add(ueNodes.Get(u));
            }
            MobilityHelper ueMobility;
            ueMobility.SetMobilityModel("ns3::RandomWaypointMobilityModel",
                                        "Speed",
                                        StringValue(speedRv),
                                        "Pause",
                                        StringValue("ns3::UniformRandomVariable[Min=1.0|Max=5.0]"),
                                        "PositionAllocator",
                                        PointerValue(disc));
            ueMobility.SetPositionAllocator(disc);
            ueMobility.Install(mine);
        }
    }

    Ptr<ListPositionAllocator> corePositionAlloc = CreateObject<ListPositionAllocator>();
    corePositionAlloc->Add(Vector(250.0, -50.0, 0.0));
    MobilityHelper coreMobility;
    coreMobility.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    coreMobility.SetPositionAllocator(corePositionAlloc);
    coreMobility.Install(remoteHostContainer);

    // ==========================================
    // Internet / EPC
    // ==========================================
    Ptr<NrPointToPointEpcHelper> epcHelper = CreateObject<NrPointToPointEpcHelper>();
    epcHelper->SetAttribute("S1uLinkDelay", TimeValue(MilliSeconds(0)));
    // X2 attributes must be set BEFORE AddX2Interface() to have any effect.
    epcHelper->SetAttribute("X2LinkDataRate", DataRateValue(DataRate("10Gbps")));
    epcHelper->SetAttribute("X2LinkDelay",
                            TimeValue(MicroSeconds(500))); // MilliSeconds(0.5) == 0 !

    Ptr<Node> pgw = epcHelper->GetPgwNode();
    Ptr<ConstantPositionMobilityModel> pgwMobility =
        pgw->GetObject<ConstantPositionMobilityModel>();
    if (!pgwMobility)
    {
        pgwMobility = CreateObject<ConstantPositionMobilityModel>();
        pgw->AggregateObject(pgwMobility);
    }
    pgwMobility->SetPosition(Vector(250.0, -30.0, 0.0));

    InternetStackHelper internet;
    internet.Install(remoteHostContainer);

    PointToPointHelper p2ph;
    p2ph.SetDeviceAttribute("DataRate", DataRateValue(DataRate("100Gb/s")));
    p2ph.SetDeviceAttribute("Mtu", UintegerValue(1500));
    p2ph.SetChannelAttribute("Delay", TimeValue(Seconds(0.000)));
    if (pcap)
    {
        p2ph.EnablePcapAll(prefix + "-slicing");
    }
    NetDeviceContainer internetDevices = p2ph.Install(pgw, remoteHost);

    Ipv4AddressHelper ipv4h;
    Ipv4StaticRoutingHelper ipv4RoutingHelper;
    ipv4h.SetBase("1.0.0.0", "255.0.0.0");
    Ipv4InterfaceContainer internetIpIfaces = ipv4h.Assign(internetDevices);
    Ptr<Ipv4StaticRouting> remoteHostStaticRouting =
        ipv4RoutingHelper.GetStaticRouting(remoteHost->GetObject<Ipv4>());
    remoteHostStaticRouting->AddNetworkRouteTo(Ipv4Address("7.0.0.0"), Ipv4Mask("255.0.0.0"), 1);

    // ==========================================
    // NR helper and operation bands
    // ==========================================
    Ptr<IdealBeamformingHelper> idealBeamformingHelper = CreateObject<IdealBeamformingHelper>();
    idealBeamformingHelper->SetAttribute("BeamformingMethod",
                                         TypeIdValue(DirectPathBeamforming::GetTypeId()));
    Ptr<NrHelper> nrHelper = CreateObject<NrHelper>();
    nrHelper->SetBeamformingHelper(idealBeamformingHelper);
    nrHelper->SetEpcHelper(epcHelper);

    CcBwpCreator ccBwpCreator;
    CcBwpCreator::SimpleOperationBandConf bandConf0(6.0e9, 100e6, 1, BandwidthPartInfo::UMa);
    OperationBandInfo band0 = ccBwpCreator.CreateOperationBandContiguousCc(bandConf0);
    CcBwpCreator::SimpleOperationBandConf bandConf1(3.5e9, 100e6, 1, BandwidthPartInfo::UMa);
    OperationBandInfo band1 = ccBwpCreator.CreateOperationBandContiguousCc(bandConf1);
    CcBwpCreator::SimpleOperationBandConf bandConf2(700e6, 10e6, 1, BandwidthPartInfo::RMa);
    OperationBandInfo band2 = ccBwpCreator.CreateOperationBandContiguousCc(bandConf2);

    nrHelper->InitializeOperationBand(&band0, NrHelper::INIT_PROPAGATION | NrHelper::INIT_CHANNEL);
    nrHelper->InitializeOperationBand(&band1, NrHelper::INIT_PROPAGATION | NrHelper::INIT_CHANNEL);
    nrHelper->InitializeOperationBand(&band2, NrHelper::INIT_PROPAGATION | NrHelper::INIT_CHANNEL);
    BandwidthPartInfoPtrVector allBwps = CcBwpCreator::GetAllBwps({band0, band1, band2});

    // ==========================================
    // Antennas
    // ==========================================
    nrHelper->SetUeAntennaAttribute("NumRows", UintegerValue(2));
    nrHelper->SetUeAntennaAttribute("NumColumns", UintegerValue(4));
    nrHelper->SetUeAntennaAttribute("AntennaElement",
                                    PointerValue(CreateObject<IsotropicAntennaModel>()));
    nrHelper->SetGnbAntennaAttribute("NumRows", UintegerValue(4));
    nrHelper->SetGnbAntennaAttribute("NumColumns", UintegerValue(8));
    nrHelper->SetGnbAntennaAttribute("AntennaElement",
                                     PointerValue(CreateObject<IsotropicAntennaModel>()));

    // ==========================================
    // BWP manager: QCI -> BWP (= slice)
    // ==========================================
    nrHelper->SetGnbBwpManagerAlgorithmAttribute("GBR_CONV_VOICE", UintegerValue(0));
    nrHelper->SetGnbBwpManagerAlgorithmAttribute("NGBR_LOW_LAT_EMBB", UintegerValue(1));
    nrHelper->SetGnbBwpManagerAlgorithmAttribute("NGBR_VIDEO_TCP_DEFAULT", UintegerValue(2));
    nrHelper->SetUeBwpManagerAlgorithmAttribute("GBR_CONV_VOICE", UintegerValue(0));
    nrHelper->SetUeBwpManagerAlgorithmAttribute("NGBR_LOW_LAT_EMBB", UintegerValue(1));
    nrHelper->SetUeBwpManagerAlgorithmAttribute("NGBR_VIDEO_TCP_DEFAULT", UintegerValue(2));

    // (1d) the weighted PF scheduler is now the one actually installed.
    nrHelper->SetSchedulerTypeId(NrMacSchedulerWeightedPF::GetTypeId());
    // 5G-LENA starts every UE at MCS 0 and only measures DL CQI on received PDSCH. With the
    // shared budget a slice may get only ~4 symbols per slot split over many UEs; at MCS 0 each
    // TB is then < 10 bytes, CreateDlDci() refuses it, nothing is ever sent, no CQI ever
    // arrives and the slice is starved forever (seen as rx = 0 for uRLLC/mMTC on busy gNBs).
    // A higher starting MCS makes the first TBs large enough; link adaptation takes over after.
    nrHelper->SetSchedulerAttribute("StartingMcsDl", UintegerValue(startMcsDl));
    if (!dlErrorModel.empty())
    {
        nrHelper->SetDlErrorModel(dlErrorModel); // AMC + UE PHY (AmcModel stays ErrorModel-based)
    }

    // ==========================================
    // Install devices
    // ==========================================
    NetDeviceContainer enbNetDev = nrHelper->InstallGnbDevice(gnbNodes, allBwps);
    NetDeviceContainer ueNetDev = nrHelper->InstallUeDevice(ueNodes, allBwps);

    const double txPower = 43.0; // dBm
    const std::string pattern = "F|F|F|F|F|F|F|F|F|F|";
    const uint32_t numerology[3] = {3, 1, 0};
    for (auto it = enbNetDev.Begin(); it != enbNetDev.End(); ++it)
    {
        Ptr<NetDevice> dev = *it;
        for (uint32_t b = 0; b < 3; ++b)
        {
            nrHelper->GetGnbPhy(dev, b)->SetAttribute("Numerology", UintegerValue(numerology[b]));
            nrHelper->GetGnbPhy(dev, b)->SetAttribute("TxPower", DoubleValue(txPower));
            if (b == 0)
            {
                // must precede "Pattern": the K1/K2 tables are generated when the pattern is set
                nrHelper->GetGnbPhy(dev, b)->SetAttribute("N1Delay", UintegerValue(urllcN1));
                nrHelper->GetGnbPhy(dev, b)->SetAttribute("N2Delay", UintegerValue(urllcN2));
                nrHelper->GetGnbPhy(dev, b)->SetAttribute("TbDecodeLatency",
                                                          TimeValue(MicroSeconds(tbDecodeUs)));
            }
            nrHelper->GetGnbPhy(dev, b)->SetAttribute("Pattern", StringValue(pattern));
        }
        // uRLLC BWP (index 0): lower BLER target -> more robust MCS, fewer HARQ retransmissions.
        // The UE's CQI uses this same AMC object (NrHelper installs it on both sides).
        auto sched0 = DynamicCast<NrMacSchedulerNs3>(DynamicCast<NrGnbNetDevice>(dev)->GetScheduler(0));
        NS_ABORT_MSG_IF(!sched0, "uRLLC BWP scheduler is not an NrMacSchedulerNs3");
        ConstCast<NrAmc>(sched0->GetDlAmc())->SetAttribute("TargetBler", DoubleValue(urllcBler));
        DynamicCast<NrGnbNetDevice>(dev)->UpdateConfig();
    }
    for (auto it = ueNetDev.Begin(); it != ueNetDev.End(); ++it)
    {
        nrHelper->GetUePhy(*it, 0)->SetAttribute("TbDecodeLatency", TimeValue(MicroSeconds(tbDecodeUs)));
        DynamicCast<NrUeNetDevice>(*it)->UpdateConfig();
    }

    // ==========================================
    // X2 between gNBs (links configured above)
    // ==========================================
    epcHelper->AddX2Interface(gnbNodes.Get(0), gnbNodes.Get(1));
    epcHelper->AddX2Interface(gnbNodes.Get(1), gnbNodes.Get(2));
    epcHelper->AddX2Interface(gnbNodes.Get(0), gnbNodes.Get(2));

    // ==========================================
    // IP on UEs
    // ==========================================
    internet.Install(ueNodes);
    Ipv4InterfaceContainer ueIpIface = epcHelper->AssignUeIpv4Address(NetDeviceContainer(ueNetDev));
    for (uint32_t j = 0; j < ueNodes.GetN(); ++j)
    {
        Ptr<Ipv4StaticRouting> ueStaticRouting =
            ipv4RoutingHelper.GetStaticRouting(ueNodes.Get(j)->GetObject<Ipv4>());
        ueStaticRouting->SetDefaultRoute(epcHelper->GetUeDefaultGatewayAddress(), 1);
    }

    // ==========================================
    // Attach
    // ==========================================
    nrHelper->AttachToClosestEnb(ueNetDev, enbNetDev);

    // ==========================================
    // Phase 1 objects (all owned here, destroyed after Simulator::Destroy)
    // ==========================================
    auto kpi = std::make_unique<SliceKpiCollector>(nGnb, nUe, MilliSeconds(windowMs), prefix);
    kpi->SetUeNodes(ueNodes);
    {
        SlaTargets sla;
        sla.delayBudgetMs = {{slaUrllcMs, slaEmbbMs, slaMmtcMs}};
        kpi->SetSlaTargets(sla);
        kpi->SetTxHeaderBytes(fixTxBytes ? 12 : 0);
    }

    // (1a) handover: traces on the RRC objects (must be after attach so the RRCs exist)
    auto ho = std::make_unique<HandoverManager>(nrHelper, enbNetDev, ueNetDev, gnbNodes, ueNodes);
    ho->ConnectTraces(kpi.get());
    kpi->SetServingGnbFn([&ho](uint32_t u) { return ho->ServingGnb(u); });
    Simulator::Schedule(Seconds(std::min(0.5, appStart * 0.5)),
                        &HandoverManager::PrintRrcStates,
                        ho.get(),
                        std::string("after-attach"));

    // (1d) run-time control hooks (shared symbol budget => zero-sum slice trade-off, D1)
    auto ctl = std::make_unique<SliceControl>(nrHelper,
                                              enbNetDev,
                                              kpi.get(),
                                              0.05,
                                              30.0,
                                              43.0,
                                              shareBudget);
    std::cout << "[CTL] shareBudget=" << ctl->GetShareBudget() << " BWP-equivalents per gNB\n";

    for (uint32_t g = 0; prbTrace && g < nGnb; ++g)
    {
        for (uint32_t s = 0; s < NUM_SLICES; ++s)
        {
            nrHelper->GetGnbPhy(enbNetDev.Get(g), s)
                ->TraceConnectWithoutContext("SlotDataStats",
                                             MakeBoundCallback(&PrbTrace, kpi.get(), g, s));
        }
    }

    // ==========================================
    // Bearers + traffic (all three flows are UdpClient/UdpServer pairs)
    // ==========================================
    const uint32_t urllcBytes = 512;
    const uint32_t embbBytes =
        1400; // payload incl. 12 B SeqTs header; < MTU so no IP fragmentation
    const uint32_t mmtcBytes = 64;

    // (1c) phase controller (needs the payload size of the eMBB flow)
    std::vector<TrafficPhase> phaseTable = phaseSpec.empty()
                                               ? TrafficPhaseController::DefaultPhases()
                                               : TrafficPhaseController::ParseSpec(phaseSpec);
    if (!trafficPhases)
    {
        phaseTable.resize(1); // constant baseline
    }
    auto phases = std::make_unique<TrafficPhaseController>(
        phaseTable,
        embbBytes,
        std::array<double, NUM_SLICES>{
            {loadScale * urllcScale, loadScale * embbScale, loadScale * mmtcScale}});
    if (attackTime >= 0.0)
    {
        phases->SetAttack(attackTime, attackFrac, attackMult, nUe);
    }

    // CQI prediction dataset (--cqiTrace)
    std::unique_ptr<CqiTraceCollector> cqiCollector;
    if (cqiTrace)
    {
        cqiCollector = std::make_unique<CqiTraceCollector>(prefix, ueNodes);
        cqiCollector->Connect();
        std::cout << "[CQI] tracing transport blocks + CQI reports to " << prefix << "-tb.csv / -cqi-report.csv\n";
    }

    // CQI prediction in the scheduler (--cqiPred)
    std::unique_ptr<CqiPredictor> cqiPredictor;
    if (cqiPred)
    {
        if (cqiModel.empty() && std::getenv("CQI_MODEL"))
        {
            cqiModel = std::getenv("CQI_MODEL");
        }
        NS_ABORT_MSG_IF(cqiModel.empty(), "--cqiPred needs --cqiModel or env CQI_MODEL");
        HandoverManager* hoP = ho.get();
        cqiPredictor = std::make_unique<CqiPredictor>(cqiModel, ueNetDev,
                                                      [hoP](uint32_t u) { return hoP->ServingGnb(u); },
                                                      5.0, 20, int(cqiHorizon), cqiMargin);
        cqiPredictor->Install(enbNetDev, 3);
        std::cout << "[CQI-PRED] model " << cqiModel << ", horizon index " << cqiHorizon << ", margin "
                  << cqiMargin << "\n";
    }

    // RIS gain model (Tier 2, --ris): beams come from the agent (or stay mid-codebook without one)
    std::unique_ptr<RisModel> risModel;
    if (ris)
    {
        HandoverManager* hoPtr = ho.get();
        risModel = std::make_unique<RisModel>(gnbNodes, ueNodes, ctl.get(),
                                              [hoPtr](uint32_t u) { return hoPtr->ServingGnb(u); },
                                              16, risMaxGainDb);
        std::cout << "[RIS] " << RisModel::kRis << " panels per gNB, max gain " << risMaxGainDb << " dB\n";
    }
    RisModel* risPtr = risModel.get();

    // ns3-gym bridge (Tier 1): the agent acts at the end of every KPI window
    Ptr<SliceGymEnv> gymEnv;
    if (gym)
    {
        gymEnv = CreateObject<SliceGymEnv>(kpi.get(), ctl.get(), nGnb, nWindows, 30.0, 43.0);
        gymEnv->SetOpenGymInterface(CreateObject<OpenGymInterface>(openGymPort));
        TrafficPhaseController* ph = phases.get();
        gymEnv->SetInfoFn(
            [ph]() { return std::string("attack=") + (ph->AttackActive() ? "1" : "0"); });
        if (risPtr)
        {
            gymEnv->SetRisGainFn([risPtr](uint32_t g, uint32_t r, uint32_t) { return risPtr->GainDb(g, r); });
            gymEnv->SetRisHooks([risPtr](uint32_t g, uint32_t r, uint32_t b) { risPtr->SetBeam(g, r, b); },
                                [risPtr]() { risPtr->Update(); });
        }
        std::cout << "[GYM] port " << openGymPort << ", " << nWindows << " states per episode\n";
    }
    kpi->SetPhaseFn([&phases]() { return phases->CurrentPhase(); });

    const uint16_t dlPortURLLC = 3000;
    const uint16_t dlPortEMBB = 4000;
    const uint16_t dlPortMMTC = 5000;
    std::map<uint16_t, std::pair<uint32_t, std::string>> portToUeSlice;
    ApplicationContainer serverApps;
    ApplicationContainer clientApps;

    auto makeBearer = [&](Ptr<NetDevice> ueDev, EpsBearer::Qci qci, uint8_t tos) {
        EpsBearer bearer(qci);
        Ptr<EpcTft> tft = Create<EpcTft>();
        EpcTft::PacketFilter pf;
        pf.localPortStart = 0;
        pf.localPortEnd = 65535;
        pf.typeOfService = tos;
        pf.typeOfServiceMask = 0xFF;
        tft->Add(pf);
        nrHelper->ActivateDedicatedEpsBearer(ueDev, bearer, tft);
    };

    auto makeFlow = [&](uint32_t u,
                        uint32_t slice,
                        uint16_t port,
                        uint8_t tos,
                        uint32_t bytes,
                        Ipv4Address ueIp) {
        UdpServerHelper server(port);
        ApplicationContainer sApp = server.Install(ueNodes.Get(u));
        serverApps.Add(sApp);

        InetSocketAddress dest(ueIp, port);
        dest.SetTos(tos);
        UdpClientHelper client(dest);
        client.SetAttribute("PacketSize", UintegerValue(bytes));
        client.SetAttribute("Interval", TimeValue(phases->InitialInterval(slice)));
        client.SetAttribute("MaxPackets", UintegerValue(0xFFFFFFFF));
        ApplicationContainer cApp = client.Install(remoteHost);
        clientApps.Add(cApp);

        Ptr<UdpClient> c = DynamicCast<UdpClient>(cApp.Get(0));
        Ptr<UdpServer> s = DynamicCast<UdpServer>(sApp.Get(0));
        kpi->RegisterFlow(u, slice, c, s); // (1b)
        phases->AddFlow(u, slice, c);      // (1c)
        portToUeSlice[port] = {u, SliceName(slice)};
    };

    for (uint32_t u = 0; u < nUe; ++u)
    {
        Ptr<NetDevice> ueDevice = ueNetDev.Get(u);
        const Ipv4Address ueIpv4 = Ipv4Address::ConvertFrom(ueIpIface.GetAddress(u));

        // one PDU session, three QoS flows classified by DSCP (ToS = DSCP << 2)
        makeBearer(ueDevice, EpsBearer::GBR_CONV_VOICE, 0xB8);         // EF   -> BWP-0 uRLLC
        makeBearer(ueDevice, EpsBearer::NGBR_LOW_LAT_EMBB, 0x28);      // AF11 -> BWP-1 eMBB
        makeBearer(ueDevice, EpsBearer::NGBR_VIDEO_TCP_DEFAULT, 0x00); // CS0  -> BWP-2 mMTC

        makeFlow(u, SLICE_URLLC, dlPortURLLC + u, 0xB8, urllcBytes, ueIpv4);
        makeFlow(u, SLICE_EMBB, dlPortEMBB + u, 0x28, embbBytes, ueIpv4);
        makeFlow(u, SLICE_MMTC, dlPortMMTC + u, 0x00, mmtcBytes, ueIpv4);
    }

    serverApps.Start(Seconds(appStart));
    clientApps.Start(Seconds(appStart));

    // Per-slice RLC t-Reordering on the UE side (see rlcReorder*Ms). The dedicated bearers are
    // activated in the order uRLLC, eMBB, mMTC, so they are the three DRBs with the highest EPS
    // bearer ids (the lowest one, if there are four, is the default bearer).
    const std::array<double, NUM_SLICES> rlcReorderMs{
        {rlcReorderUrllcMs, rlcReorderEmbbMs, rlcReorderMmtcMs}};
    auto applyRlcTimers = [&ueNetDev, nUe, rlcReorderMs]() {
        uint32_t nSet = 0;
        uint32_t nUeOk = 0;
        for (uint32_t u = 0; u < nUe; ++u)
        {
            Ptr<NrUeNetDevice> dev = DynamicCast<NrUeNetDevice>(ueNetDev.Get(u));
            if (!dev || !dev->GetRrc())
            {
                continue;
            }
            ObjectMapValue drbs;
            dev->GetRrc()->GetAttribute("DataRadioBearerMap", drbs);
            std::vector<std::pair<uint8_t, Ptr<LteRlcUm>>> v;
            for (auto it = drbs.Begin(); it != drbs.End(); ++it)
            {
                Ptr<LteDataRadioBearerInfo> info = DynamicCast<LteDataRadioBearerInfo>(it->second);
                if (info)
                {
                    v.emplace_back(info->m_epsBearerIdentity, DynamicCast<LteRlcUm>(info->m_rlc));
                }
            }
            if (v.size() < NUM_SLICES)
            {
                continue; // bearers not set up yet
            }
            std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            const size_t off = v.size() - NUM_SLICES;
            ++nUeOk;
            for (uint32_t s = 0; s < NUM_SLICES; ++s)
            {
                if (v[off + s].second && rlcReorderMs[s] > 0.0)
                {
                    v[off + s].second->SetAttribute("ReorderingTimer",
                                                    TimeValue(Seconds(rlcReorderMs[s] / 1000.0)));
                    ++nSet;
                }
            }
        }
        std::cout << "[RLC] t-Reordering uRLLC/eMBB/mMTC = " << rlcReorderMs[0] << "/"
                  << rlcReorderMs[1] << "/" << rlcReorderMs[2] << " ms set on " << nSet
                  << " DRBs of " << nUeOk << "/" << nUe << " UEs" << std::endl;
    };
    Simulator::Schedule(Seconds(std::max(0.0, appStart - 0.01)), applyRlcTimers);
    serverApps.Stop(Seconds(simTime + 0.2));
    clientApps.Stop(Seconds(simTime));

    // ==========================================
    // Episode start: everything that must begin together at t = appStart
    // ==========================================
    std::vector<int> initialGnb(nUe, -1);
    Simulator::Schedule(Seconds(appStart), [&]() {
        for (uint32_t u = 0; u < nUe; ++u)
        {
            initialGnb[u] = ho->ServingGnb(u);
        }
        phases->Schedule(phaseCycleS, simTime - appStart); // (1c) phase changes
        kpi->Start(nWindows); // (1b) first window starts now
        // (1d) equal weights => every slice gets shareBudget/3 of its BWP symbols
        ctl->SetSliceWeightsAll({{1.0, 1.0, 1.0}});
        for (uint32_t g = 0; g < nGnb; ++g)
        {
            ctl->SetTxPowerFraction(g, 1.0);
        }
        if (hoMode == "scripted" || hoMode == "rrc")
        {
            ho->SetRrcHandover(hoMode == "rrc");
            ho->StartScripted(MilliSeconds(windowMs),
                              hoHyst,
                              MilliSeconds(static_cast<int64_t>(hoTttMs)),
                              Seconds(hoDwell),
                              hoPlExp);
        }
    });

    if (weightTest)
    {
        // Proof that the weights act: with the shared budget, eMBB (weight 0.25 vs 1, 1) gets a
        // smaller share in [+10 s, +20 s) while uRLLC and mMTC get a larger one.
        Simulator::Schedule(Seconds(appStart + 10.0), [&]() {
            ctl->SetSliceWeightsAll({{1.0, 0.25, 1.0}});
            const auto& s = ctl->GetShares(0);
            std::cout << "[WEIGHT-TEST] t=" << Simulator::Now().GetSeconds()
                      << "s shares gNB0 uRLLC/eMBB/mMTC = " << s[0] << "/" << s[1] << "/" << s[2]
                      << "\n";
        });
        Simulator::Schedule(Seconds(appStart + 20.0), [&]() {
            ctl->SetSliceWeightsAll({{1.0, 1.0, 1.0}});
            const auto& s = ctl->GetShares(0);
            std::cout << "[WEIGHT-TEST] t=" << Simulator::Now().GetSeconds()
                      << "s shares gNB0 uRLLC/eMBB/mMTC = " << s[0] << "/" << s[1] << "/" << s[2]
                      << "\n";
        });
    }

    kpi->SetStepCallback([printEvery, nGnb, gymEnv, risPtr](const StepKpi& r) {
        if (risPtr)
        {
            risPtr->Update(); // UEs moved: refresh gains before they are observed
        }
        if (printEvery > 0 && r.step % printEvery == 0)
        {
            std::cout << "[STEP " << r.step << "] t=" << r.t << "s phase=" << r.phase;
            for (uint32_t g = 0; g < nGnb; ++g)
            {
                const auto& k = r.gnb[g];
                std::cout << " | gNB" << g << " nUE=" << k.nUe << " eMBB=" << std::fixed
                          << std::setprecision(1) << k.slice[SLICE_EMBB].tputMbps
                          << "Mbps uRLLC-p99=" << std::setprecision(2)
                          << k.slice[SLICE_URLLC].p99DelayMs << "ms";
            }
            std::cout << "\n";
        }
        if (gymEnv)
        {
            gymEnv->OnStep(r); // blocks until the Python agent has answered
        }
    });

    // ==========================================
    // Flow Monitor (legacy end-of-run statistics; off by default)
    // ==========================================
    FlowMonitorHelper flowmonHelper;
    Ptr<FlowMonitor> monitor;
    if (flowmon)
    {
        monitor = flowmonHelper.InstallAll();
    }

    if (nrTraces)
    {
        nrHelper->EnableTraces();
    }

    Simulator::Stop(Seconds(simTime + 0.5));
    Simulator::Run();
    if (gymEnv)
    {
        gymEnv->NotifySimulationEnd(); // final handshake so Python can close cleanly
    }

    // ==========================================
    // Post-run
    // ==========================================
    kpi->Finish();
    ho->PrintSummary();
    ho->WriteCsv(prefix + "-handover-events.csv");
    std::cout << "[OUTPUT] " << prefix << "-step-kpi.csv, -gnb-step.csv, -ue-step.csv, "
              << "-ue-flow-step.csv, -handover-events.csv\n";

    // Initial vs. final serving gNB per UE (the old code wrote the same value twice)
    {
        std::ofstream f(prefix + "-ue-serving.csv");
        f << "UE_ID,Initial_gNB,Final_gNB,Changed\n";
        for (uint32_t u = 0; u < nUe; ++u)
        {
            const int fin = ho->ServingGnb(u);
            f << u << "," << initialGnb[u] << "," << fin << "," << (fin != initialGnb[u] ? 1 : 0)
              << "\n";
        }
    }

    if (flowmon)
    {
        monitor->CheckForLostPackets();
        monitor->SerializeToXmlFile(prefix + "-flow-stats.xml", true, true);
        Ptr<Ipv4FlowClassifier> classifier =
            DynamicCast<Ipv4FlowClassifier>(flowmonHelper.GetClassifier());
        FlowMonitor::FlowStatsContainer stats = monitor->GetFlowStats();

        std::ofstream ueSliceCsv(prefix + "-ue-slice-stats.csv");
        ueSliceCsv << "UE_ID,Slice,Dest_Port,Tx_Packets,Rx_Packets,Throughput_Mbps,Mean_Delay_ms,"
                      "Loss_Rate\n";
        for (auto i = stats.begin(); i != stats.end(); ++i)
        {
            Ipv4FlowClassifier::FiveTuple t = classifier->FindFlow(i->first);
            auto m = portToUeSlice.find(t.destinationPort);
            if (m == portToUeSlice.end())
            {
                continue; // control-plane / non-slice flow
            }
            const auto& fs = i->second;
            const double tput = fs.rxBytes * 8.0 / episodeLen / 1e6;
            const double delay =
                fs.rxPackets > 0 ? fs.delaySum.GetSeconds() * 1e3 / fs.rxPackets : 0.0;
            const double loss =
                fs.txPackets > 0 ? double(fs.txPackets - fs.rxPackets) / fs.txPackets : 0.0;
            ueSliceCsv << m->second.first << "," << m->second.second << "," << t.destinationPort
                       << "," << fs.txPackets << "," << fs.rxPackets << "," << std::fixed
                       << std::setprecision(4) << tput << "," << delay << ","
                       << std::setprecision(6) << loss << "\n";
        }
    }

    if (cqiPredictor)
    {
        cqiPredictor->PrintStats(std::cout);
    }
    Simulator::Destroy();
    return 0;
}