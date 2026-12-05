/* -*-  Mode: C++; c-file-style: "gnu"; indent-tabs-mode:nil; -*- */
//
// slice-control.h   (Phase 1d, v2: shared symbol budget, resolves decision D1)
//
// Run-time control hooks used by the RL action:  w_BWP[3]  and  p_tx.
//
//   SetSliceWeights(gnb, w)   w = raw agent output, any non-negative numbers.
//        1. sanitised (NaN/negative -> 0), clipped to [0,1]
//        2. normalised to sum 1, then a floor is enforced (no slice is switched off)
//        3. converted to per-slice resource shares with a SHARED BUDGET B (water-filling):
//              share_s = min(1, level * w_s),   sum_s share_s = min(B, 3)
//           B is measured in "BWP-equivalents": B = 1 means the DU can fill the DL symbols of
//           one BWP in total, split between the three slices. More share for one slice now
//           means less for the others (zero-sum), exactly like the Python mock.
//        4. pushed to the WeightedPF scheduler of BWP s on that gNB:
//              Weight        = w_s
//              ResourceShare = share_s
//
//   SetTxPowerFraction(gnb, p)   p in [0,1] -> [minDbm, maxDbm], applied to every BWP PHY.
//
// IMPORTANT: call these only from an event (Simulator::Schedule...) at a step boundary,
// never from inside a scheduler/PHY callback.
//
// NOTE: with B = 1 and equal weights every slice gets 1/3 of its BWP symbols (NOT 100 % as in v1).
// Use --shareBudget to tune how tight the trade-off is (B = 3 disables it: every slice 100 %).
//
#ifndef SLICE_CONTROL_H
#define SLICE_CONTROL_H

#include "nr-mac-scheduler-wpf.h"
#include "slice-kpi-collector.h"

#include "ns3/nr-module.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>

namespace slicing
{

using namespace ns3;

class SliceControl
{
  public:
    SliceControl(Ptr<NrHelper> nrHelper,
                 NetDeviceContainer gnbDevs,
                 SliceKpiCollector* kpi,
                 double weightFloor = 0.05,
                 double txMinDbm = 30.0,
                 double txMaxDbm = 43.0,
                 double shareBudget = 1.0)
        : m_nr(nrHelper),
          m_gnb(gnbDevs),
          m_kpi(kpi),
          m_floor(weightFloor),
          m_pMin(txMinDbm),
          m_pMax(txMaxDbm),
          m_budget(ClampBudget(shareBudget)),
          m_w(gnbDevs.GetN(), {{1.0 / 3, 1.0 / 3, 1.0 / 3}}),
          m_share(gnbDevs.GetN(), {{1.0, 1.0, 1.0}}),
          m_p(gnbDevs.GetN(), 1.0),
          m_risDb(gnbDevs.GetN(), 0.0)
    {
    }

    /// Change the shared budget (takes effect at the next SetSliceWeights call).
    void SetShareBudget(double b)
    {
        m_budget = ClampBudget(b);
    }

    double GetShareBudget() const
    {
        return m_budget;
    }

    /// Normalise raw agent output: sanitise, normalise to sum 1, enforce floor.
    std::array<double, NUM_SLICES> Normalise(std::array<double, NUM_SLICES> w) const
    {
        double sum = 0;
        for (auto& x : w)
        {
            x = (std::isfinite(x) && x > 0.0) ? std::min(1.0, x) : 0.0;
            sum += x;
        }
        if (sum <= 1e-12)
        {
            return {{1.0 / 3, 1.0 / 3, 1.0 / 3}};
        }
        for (auto& x : w)
        {
            x = std::max(x / sum, m_floor);
        }
        sum = w[0] + w[1] + w[2];
        for (auto& x : w)
        {
            x /= sum;
        }
        return w;
    }

    /// Water-filling: shares proportional to w, each capped at 1, summing to min(budget, 3).
    /// w must already be normalised (non-negative). Mirrors ai/envs/shares.py.
    std::array<double, NUM_SLICES> Shares(const std::array<double, NUM_SLICES>& w) const
    {
        std::array<double, NUM_SLICES> sh{{0.0, 0.0, 0.0}};
        std::array<bool, NUM_SLICES> capped{{false, false, false}};
        const double budget = std::min(m_budget, static_cast<double>(NUM_SLICES));
        for (uint32_t iter = 0; iter <= NUM_SLICES; ++iter)
        {
            double wsum = 0.0;
            double used = 0.0;
            for (uint32_t s = 0; s < NUM_SLICES; ++s)
            {
                if (capped[s])
                {
                    used += 1.0;
                }
                else
                {
                    wsum += w[s];
                }
            }
            if (wsum <= 1e-12)
            {
                break;
            }
            const double level = std::max(0.0, budget - used) / wsum;
            bool changed = false;
            for (uint32_t s = 0; s < NUM_SLICES; ++s)
            {
                if (capped[s])
                {
                    sh[s] = 1.0;
                    continue;
                }
                sh[s] = level * w[s];
                if (sh[s] > 1.0)
                {
                    sh[s] = 1.0;
                    capped[s] = true;
                    changed = true;
                }
            }
            if (!changed)
            {
                break;
            }
        }
        return sh;
    }

    /// Apply slice weights on one gNB. Returns the (normalised) weights that were applied.
    std::array<double, NUM_SLICES> SetSliceWeights(uint32_t gnb,
                                                   const std::array<double, NUM_SLICES>& raw)
    {
        NS_ABORT_MSG_IF(gnb >= m_gnb.GetN(), "SetSliceWeights: bad gNB index");
        const auto w = Normalise(raw);
        const auto sh = Shares(w);
        for (uint32_t s = 0; s < NUM_SLICES; ++s)
        {
            Ptr<NrMacScheduler> base = m_nr->GetScheduler(m_gnb.Get(gnb), s);
            Ptr<NrMacSchedulerWeightedPF> wpf = DynamicCast<NrMacSchedulerWeightedPF>(base);
            NS_ABORT_MSG_IF(
                !wpf,
                "BWP " << s
                       << " scheduler is not NrMacSchedulerWeightedPF - call "
                          "nrHelper->SetSchedulerTypeId(NrMacSchedulerWeightedPF::GetTypeId()) "
                          "BEFORE InstallGnbDevice");
            wpf->SetSliceType(static_cast<uint8_t>(s));
            wpf->SetWeight(w[s]);
            wpf->SetResourceShare(sh[s]); // scheduler clamps to [0.01, 1]
        }
        m_w[gnb] = w;
        m_share[gnb] = sh;
        PublishControl(gnb);
        return w;
    }

    /// Apply the same raw weights on all gNBs.
    void SetSliceWeightsAll(const std::array<double, NUM_SLICES>& raw)
    {
        for (uint32_t g = 0; g < m_gnb.GetN(); ++g)
        {
            SetSliceWeights(g, raw);
        }
    }

    /// p in [0,1] -> dBm range, on every BWP of the gNB.
    double SetTxPowerFraction(uint32_t gnb, double p)
    {
        NS_ABORT_MSG_IF(gnb >= m_gnb.GetN(), "SetTxPowerFraction: bad gNB index");
        p = std::isfinite(p) ? std::min(1.0, std::max(0.0, p)) : 1.0;
        const double dbm = m_pMin + p * (m_pMax - m_pMin);
        m_p[gnb] = p;
        ApplyPhyPower(gnb);
        PublishControl(gnb);
        return dbm;
    }

    /// RIS model (ris-model.h): effective SNR gain of the gNB's served UEs, applied as an EIRP
    /// offset on its PHYs. The energy accounting keeps using the real power fraction p.
    void SetRisBoostDb(uint32_t gnb, double db)
    {
        m_risDb.at(gnb) = std::isfinite(db) ? std::max(0.0, db) : 0.0;
        ApplyPhyPower(gnb);
    }

    double GetRisBoostDb(uint32_t gnb) const
    {
        return m_risDb.at(gnb);
    }

    const std::array<double, NUM_SLICES>& GetWeights(uint32_t gnb) const
    {
        return m_w.at(gnb);
    }

    /// Resource shares currently in force on a gNB (what the schedulers were told).
    const std::array<double, NUM_SLICES>& GetShares(uint32_t gnb) const
    {
        return m_share.at(gnb);
    }

    double GetTxPowerFraction(uint32_t gnb) const
    {
        return m_p.at(gnb);
    }

  private:
    void ApplyPhyPower(uint32_t gnb)
    {
        const double dbm = m_pMin + m_p[gnb] * (m_pMax - m_pMin) + m_risDb[gnb];
        for (uint32_t s = 0; s < NUM_SLICES; ++s)
        {
            m_nr->GetGnbPhy(m_gnb.Get(gnb), s)->SetAttribute("TxPower", DoubleValue(dbm));
        }
    }

    static double ClampBudget(double b)
    {
        if (!std::isfinite(b))
        {
            return 1.0;
        }
        return std::min(static_cast<double>(NUM_SLICES), std::max(0.1, b));
    }

    void PublishControl(uint32_t gnb)
    {
        if (m_kpi)
        {
            m_kpi->SetAppliedControl(gnb, m_w[gnb], m_share[gnb], m_p[gnb]);
        }
    }

    Ptr<NrHelper> m_nr;
    NetDeviceContainer m_gnb;
    SliceKpiCollector* m_kpi;
    double m_floor, m_pMin, m_pMax;
    double m_budget;
    std::vector<std::array<double, NUM_SLICES>> m_w;
    std::vector<std::array<double, NUM_SLICES>> m_share;
    std::vector<double> m_p;
    std::vector<double> m_risDb;
};

} // namespace slicing

#endif // SLICE_CONTROL_H