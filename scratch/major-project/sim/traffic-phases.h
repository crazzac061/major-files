/* -*-  Mode: C++; c-file-style: "gnu"; indent-tabs-mode:nil; -*- */
//
// traffic-phases.h   (Phase 1c)
//
// Four-phase, 50 s episode (proposal Table 5.3). All times are relative to the
// episode start (= application start time).
//
//   Phase  Time      uRLLC          eMBB       mMTC
//   0 Baseline   0-15   512 B / 1 ms    50 Mbps    64 B / 100 ms
//   1 uRLLC burst 15-30 512 B / 0.5 ms  20 Mbps    64 B / 100 ms
//   2 eMBB surge 30-45  512 B / 1 ms   100 Mbps    64 B / 100 ms
//   3 mMTC flood 45-50  512 B / 1 ms    50 Mbps    64 B / 10 ms
//
// Per-slice load scales (calibration, see tools/capacity_sweep.py) multiply every rate of
// that slice. Adversarial mode (proposal 5.4.3): from `attackS` on, the mMTC flows of the first
// round(attackFrac * nUe) UEs send `attackMult` times faster with UNCHANGED DSCP marking; the
// attack survives later phase changes.
//
// All flows must be UdpClient applications: the rate is changed at run time by
// rewriting the "Interval" attribute (UdpClient reads it each time it schedules
// the next packet). The eMBB interval is derived from the target rate:
//     interval = payloadBytes * 8 / rate
//
#ifndef TRAFFIC_PHASES_H
#define TRAFFIC_PHASES_H

#include "slice-kpi-collector.h" // SliceId

#include "ns3/applications-module.h"
#include "ns3/core-module.h"

#include <array>
#include <cmath>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace slicing
{

using namespace ns3;

struct TrafficPhase
{
    const char* name;
    double startS; // relative to episode start
    double urllcIntervalMs;
    double embbMbps;
    double mmtcIntervalMs;
};

class TrafficPhaseController
{
  public:
    static std::vector<TrafficPhase> DefaultPhases()
    {
        return {{"baseline", 0.0, 1.0, 50.0, 100.0},
                {"urllc-burst", 15.0, 0.5, 20.0, 100.0},
                {"embb-surge", 30.0, 1.0, 100.0, 100.0},
                {"mmtc-flood", 45.0, 1.0, 50.0, 10.0}};
    }

    /// Parse "start:urllcIntervalMs:embbMbps:mmtcIntervalMs/..." (phases sorted by start, first at 0).
    static std::vector<TrafficPhase> ParseSpec(const std::string& spec)
    {
        std::vector<TrafficPhase> out;
        std::stringstream ss(spec);
        std::string item;
        while (std::getline(ss, item, '/'))
        {
            double v[4];
            char c1, c2, c3;
            std::stringstream is(item);
            if (!(is >> v[0] >> c1 >> v[1] >> c2 >> v[2] >> c3 >> v[3]) || c1 != ':' || c2 != ':' ||
                c3 != ':' || v[1] <= 0 || v[2] <= 0 || v[3] <= 0 ||
                (!out.empty() && v[0] <= out.back().startS))
            {
                NS_FATAL_ERROR("bad --phaseSpec entry '" << item << "'");
            }
            out.push_back({"custom", v[0], v[1], v[2], v[3]});
        }
        if (out.empty() || out.front().startS != 0.0)
        {
            NS_FATAL_ERROR("--phaseSpec must start with a phase at 0 s");
        }
        return out;
    }

    /// payload sizes must match the PacketSize given to the UdpClients.
    /// sliceScale[s] multiplies every rate of slice s (uRLLC, eMBB, mMTC).
    TrafficPhaseController(std::vector<TrafficPhase> phases,
                           uint32_t embbPayloadBytes,
                           std::array<double, NUM_SLICES> sliceScale = {{1.0, 1.0, 1.0}})
        : m_phases(std::move(phases)),
          m_embbBytes(embbPayloadBytes),
          m_scale(sliceScale)
    {
        for (auto& x : m_scale)
        {
            x = (std::isfinite(x) && x > 0.0) ? x : 1.0;
        }
    }

    /// Adversarial mMTC injection (call before Schedule()). startS < 0 disables it.
    void SetAttack(double startS, double frac, double mult, uint32_t nUe)
    {
        m_attackS = startS;
        m_attackMult = (std::isfinite(mult) && mult > 0.0) ? mult : 1.0;
        const uint32_t n = static_cast<uint32_t>(
            std::lround(std::min(1.0, std::max(0.0, frac)) * static_cast<double>(nUe)));
        m_attackers.clear();
        for (uint32_t u = 0; u < n; ++u)
        {
            m_attackers.insert(u);
        }
    }

    bool AttackActive() const
    {
        return m_attackOn;
    }

    void AddFlow(uint32_t ue, uint32_t slice, Ptr<UdpClient> client)
    {
        m_flows.push_back({ue, slice, client});
    }

    /// Initial Interval for a slice at phase 0 (use it when creating the UdpClient).
    Time InitialInterval(uint32_t slice) const
    {
        return IntervalFor(m_phases.front(), slice, false);
    }

    /// Schedule every phase change. Call once, at episode start (Now == episode start).
    /// Call at the episode start. cycleS > 0 repeats the phase table every cycleS seconds until
    /// untilS (Non-RT training needs episodes longer than one 50 s cycle); 0 = play it once.
    void Schedule(double cycleS = 0.0, double untilS = 0.0)
    {
        for (double base = 0.0;; base += cycleS)
        {
            for (size_t i = 0; i < m_phases.size(); ++i)
            {
                const double t = base + m_phases[i].startS;
                if (base > 0.0 && t >= untilS)
                {
                    break;
                }
                Simulator::Schedule(Seconds(t), &TrafficPhaseController::Apply, this, i, true);
            }
            if (cycleS <= 0.0 || base + cycleS >= untilS)
            {
                break;
            }
        }
        if (m_attackS >= 0.0 && !m_attackers.empty())
        {
            Simulator::Schedule(Seconds(m_attackS), &TrafficPhaseController::StartAttack, this);
        }
    }

    int CurrentPhase() const
    {
        return m_current;
    }

    const std::vector<TrafficPhase>& Phases() const
    {
        return m_phases;
    }

  private:
    struct Flow
    {
        uint32_t ue;
        uint32_t slice;
        Ptr<UdpClient> client;
    };

    Time IntervalFor(const TrafficPhase& ph, uint32_t slice, bool attacked) const
    {
        double sec = 1.0;
        switch (slice)
        {
        case SLICE_URLLC:
            sec = ph.urllcIntervalMs * 1e-3 / m_scale[SLICE_URLLC];
            break;
        case SLICE_EMBB:
            sec = m_embbBytes * 8.0 / (ph.embbMbps * 1e6 * m_scale[SLICE_EMBB]);
            break;
        default:
            sec = ph.mmtcIntervalMs * 1e-3 / m_scale[SLICE_MMTC];
            if (attacked)
            {
                sec /= m_attackMult;
            }
            break;
        }
        // never below 1 us (UdpClient would flood the event queue)
        return NanoSeconds(std::max<int64_t>(1000, static_cast<int64_t>(std::llround(sec * 1e9))));
    }

    bool IsAttacker(const Flow& f) const
    {
        return m_attackOn && f.slice == SLICE_MMTC && m_attackers.count(f.ue) > 0;
    }

    void StartAttack()
    {
        m_attackOn = true;
        std::cout << "[ATTACK] t=" << Simulator::Now().GetSeconds() << "s mMTC x" << m_attackMult
                  << " on " << m_attackers.size() << " UEs (DSCP unchanged)\n";
        if (m_current >= 0)
        {
            Apply(static_cast<size_t>(m_current), false);
        }
    }

    void Apply(size_t i, bool announce = true)
    {
        m_current = static_cast<int>(i);
        const TrafficPhase& ph = m_phases[i];
        for (auto& f : m_flows)
        {
            f.client->SetAttribute("Interval", TimeValue(IntervalFor(ph, f.slice, IsAttacker(f))));
        }
        if (!announce)
        {
            return;
        }
        std::cout << "[PHASE] t=" << Simulator::Now().GetSeconds() << "s -> " << i << " ("
                  << ph.name << ")  uRLLC " << ph.urllcIntervalMs << " ms, eMBB " << ph.embbMbps
                  << " Mbps, mMTC " << ph.mmtcIntervalMs << " ms\n";
    }

    std::vector<TrafficPhase> m_phases;
    uint32_t m_embbBytes;
    std::array<double, NUM_SLICES> m_scale;
    std::vector<Flow> m_flows;
    int m_current{-1};
    double m_attackS{-1.0};
    double m_attackMult{1.0};
    std::set<uint32_t> m_attackers;
    bool m_attackOn{false};
};

} // namespace slicing

#endif // TRAFFIC_PHASES_H