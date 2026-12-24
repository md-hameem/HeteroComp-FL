"""Exact deterministic CPU replay of WISDM-W & UCI-HAR per-tier outcomes & stop-at-first-cap waste."""

from __future__ import annotations

import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from heterocomp.config import load_config  # noqa: E402
from heterocomp.repro import RunRngs  # noqa: E402
from heterocomp.systems.budget import compute_client_budget  # noqa: E402
from heterocomp.systems.hardware import compute_local_compute_time_s, load_hardware_tiers  # noqa: E402
from heterocomp.systems.radio import sample_csi_rate_estimate, sample_rayleigh_rate_bps  # noqa: E402
from heterocomp.types import ChannelSample  # noqa: E402


def replay_dataset(cfg: dict, ds: str, radio_speed: str, frame_bits_fn) -> dict:
    tiers = load_hardware_tiers(cfg)
    tier_list = list(tiers.values())
    # 60/30/10 mix for N=100
    client_tiers = {}
    for cid in range(100):
        if cid < 60:
            client_tiers[cid] = tier_list[0]
        elif cid < 90:
            client_tiers[cid] = tier_list[1]
        else:
            client_tiers[cid] = tier_list[2]
    local_steps = int(cfg["federated"]["local_steps_S"])
    bs = int(cfg["federated"]["batch_size"])
    mflops = float(cfg["models"][ds]["flops_per_sample_mflops"])
    flops_per_step = mflops * 1e6 * bs
    rp = cfg["radio_profiles"]["nb_iot" if "kbps" in radio_speed and "250" not in radio_speed else "lte_m"]
    median_bps = 50_000.0 if "50" in radio_speed else (100_000.0 if "100" in radio_speed else 250_000.0)
    access_delay_s = float(rp["access_delay_s"])

    d_map = {"uci_har": 19238, "wisdm": 11218, "edge_iiot": 15247}
    d = d_map[ds]

    # Accumulate across 5 seeds x 200 rounds x 20 clients = 20,000 client-rounds
    stats: dict[str, dict[str, float]] = {
        t.name: {
            "total": 0,
            "delivered": 0,
            "abstained": 0,
            "dl_only": 0,
            "e_only": 0,
            "simul": 0,
            "dl_proxy_b": 0.0,
            "first_cap_dl_only_b": 0.0,
            "first_cap_simul_b": 0.0,
            "first_cap_e_only_b": 0.0,
        }
        for t in tier_list
    }
    for seed in (13, 29, 47, 71, 101):
        rngs = RunRngs(seed, num_clients=100, mode="split")
        for _rnd in range(200):
            chosen = rngs.selection.choice(100, size=20, replace=False)
            for cid in chosen:
                tier = client_tiers[int(cid)]
                deadline_s = float(cfg["deadlines"][tier.name][radio_speed])
                sim_comp_s = compute_local_compute_time_s(local_steps, flops_per_step, tier)
                rate_bps = sample_rayleigh_rate_bps(median_bps, rngs.channel)
                _, est_rate_bps = sample_csi_rate_estimate(
                    rate_bps,
                    rngs.csi,
                    model="gaussian_log_normal",
                    error_sigma=0.20,
                    backoff_factor=0.90,
                )
                est_ch = ChannelSample(rate_bps=est_rate_bps, access_delay_s=access_delay_s, deadline_s=deadline_s)
                est_b = compute_client_budget(tier, est_ch, sim_comp_s, enforce_energy_cap=True)
                st = stats[tier.name]
                st["total"] += 1
                wb = frame_bits_fn(est_b.total_bits, d)
                if wb <= 0:
                    st["abstained"] += 1
                    continue
                tx_s = wb / rate_bps + access_delay_s
                e_j = tier.active_power_w * (sim_comp_s + wb / rate_bps)
                fail_dl = tx_s > deadline_s
                fail_e = e_j > tier.max_energy_j
                t_avail = max(0.0, deadline_s - access_delay_s)
                e_avail_s = max(0.0, tier.max_energy_j / tier.active_power_w - sim_comp_s)
                cap_dl_b = math.floor(rate_bps * t_avail) / 8.0
                first_cap_b = min((wb + 7) // 8, math.floor(rate_bps * min(t_avail, e_avail_s)) / 8.0)
                if fail_dl and fail_e:
                    st["simul"] += 1
                    st["dl_proxy_b"] += cap_dl_b
                    st["first_cap_simul_b"] += first_cap_b
                elif fail_dl:
                    st["dl_only"] += 1
                    st["dl_proxy_b"] += cap_dl_b
                    st["first_cap_dl_only_b"] += first_cap_b
                elif fail_e:
                    st["e_only"] += 1
                    st["first_cap_e_only_b"] += first_cap_b
                else:
                    st["delivered"] += 1
    return stats


def _approx_stc02_bits(budget_bits: int, d: int) -> int:
    # Approximate exact 2% 1-bit GR frame bits: hdr(384)+scale(32)+k*(~6+1) for random support
    if budget_bits <= 417:
        return 0
    k_tgt = int(0.02 * d)
    bpt = 7.0 if d == 11218 else 7.1
    need = int(416 + k_tgt * bpt)
    if need <= budget_bits:
        return need
    k_cap = (budget_bits - 416) // 8
    return int(416 + k_cap * 8) if k_cap >= 1 else 0


def main() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "p2_evidence.yaml")
    for ds in ("wisdm", "uci_har"):
        for radio in ("50kbps_extreme", "100kbps_tight"):
            st = replay_dataset(cfg, ds, radio, _approx_stc02_bits)
            print(f"\n=== {ds.upper()} @ {radio} (5 seeds x 4,000 = 20,000 client-rounds, STC-2% proxy) ===")
            tot_dl_only = tot_simul = tot_e_only = tot_all = 0
            tot_proxy_kb = tot_fc_dl = tot_fc_sim = tot_fc_e = 0.0
            for tname, v in st.items():
                n = v["total"]
                tot_all += n
                tot_dl_only += v["dl_only"]
                tot_simul += v["simul"]
                tot_e_only += v["e_only"]
                tot_proxy_kb += v["dl_proxy_b"] / 1024.0 / 5.0
                tot_fc_dl += v["first_cap_dl_only_b"] / 1024.0 / 5.0
                tot_fc_sim += v["first_cap_simul_b"] / 1024.0 / 5.0
                tot_fc_e += v["first_cap_e_only_b"] / 1024.0 / 5.0
                print(
                    f"  {tname:18s}: n={int(n):5d} deliv={int(v['delivered']):5d} abst={int(v['abstained']):3d} "
                    f"dl_only={int(v['dl_only']):3d} e_only={int(v['e_only']):3d} simul={int(v['simul']):3d} | "
                    f"proxy={v['dl_proxy_b']/1024/5:5.2f}KB fc_dl={v['first_cap_dl_only_b']/1024/5:5.2f}KB fc_e={v['first_cap_e_only_b']/1024/5:5.2f}KB"
                )
            print(
                f"  TOTAL/SEED (4000) : Lost={(tot_dl_only+tot_simul)/tot_all*100:.2f}% "
                f"E-Drop={tot_e_only/tot_all*100:.2f}% Simul={tot_simul/tot_all*100:.3f}% | "
                f"proxy={tot_proxy_kb:.2f}KB | fc_dl={tot_fc_dl:.2f}KB fc_sim={tot_fc_sim:.2f}KB fc_e={tot_fc_e:.2f}KB (fc_all={tot_fc_dl+tot_fc_sim+tot_fc_e:.2f}KB)"
            )


if __name__ == "__main__":
    main()
