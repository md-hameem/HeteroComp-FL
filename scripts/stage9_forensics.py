"""Stage 9 CPU-only code & archive forensics extractor.

Extracts exact ground-truth facts from src/heterocomp/, configs/base.yaml,
experiments/*.json, and extracted P2 archives in scratch before editing LaTeX.
Zero GPU training is executed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any

from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = REPO_ROOT / "experiments"
P2 = Path(
    r"C:\Users\Hamim\.gemini\antigravity\brain\56326962-f086-4787-95ca-9a8a8fc2d7c9\scratch\p2_all_extract\runs_p2_evidence\p2_evidence"
)


def _load(name: str) -> Any:
    return json.loads((EXP_DIR / name).read_text(encoding="utf-8"))


def check_edge_paired_b2t() -> None:
    print("=== 1. EDGE-IIOTSET 6-REGIME PAIRED B2T STATS ===")
    va = _load("p2_val_anchors.json")["anchors"]
    regimes = [
        ("Track A 100k", P2 / "main" / "100kbps_tight" / "track_a" / "edge_iiot", "track_a|alpha=natural|edge_iiot"),
        ("alpha=0.5 100k", P2 / "alpha05" / "100kbps_tight" / "track_b_alpha0.5" / "edge_iiot", "track_b|alpha=0.5|edge_iiot"),
        ("RC (a=0.1) 100k", P2 / "rc_non_iid" / "100kbps_tight" / "rc_non_iid_alpha0.1" / "edge_iiot", "rc_non_iid|alpha=0.1|edge_iiot"),
        ("alpha=0.1 50k", P2 / "radios" / "50kbps_extreme" / "track_b_alpha0.1" / "edge_iiot", "track_b|alpha=0.1|edge_iiot"),
        ("alpha=0.1 100k", P2 / "main" / "100kbps_tight" / "track_b_alpha0.1" / "edge_iiot", "track_b|alpha=0.1|edge_iiot"),
        ("alpha=0.1 250k", P2 / "radios" / "250kbps_loose" / "track_b_alpha0.1" / "edge_iiot", "track_b|alpha=0.1|edge_iiot"),
    ]
    for label, base, ak in regimes:
        tau = float(va[ak]["mean_tau"])
        hc_k, st_k, hc_r, st_r = [], [], [], []
        for s in (13, 29, 47, 71, 101):
            for m, kl, rl in (("heterocomp", hc_k, hc_r), ("stc_capped_gr_02", st_k, st_r)):
                rp = base / m / f"seed_{s}" / "round_metrics.jsonl"
                st, hr, hk = 0, None, None
                for line in rp.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    st = st + 1 if float(row["ema_score"]) >= tau else 0
                    if st >= 2:
                        hr = int(row["round_idx"])
                        hk = float(row["sim_cum_bytes"]) / 1024.0
                        break
                rl.append(hr)
                kl.append(hk)
        med_hc, med_st = median(hc_k), median(st_k)
        mean_hc, mean_st = mean(hc_k), mean(st_k)
        diffs = [h - st for h, st in zip(hc_k, st_k, strict=True)]
        ratios = [st / h for h, st in zip(hc_k, st_k, strict=True)]
        wins = sum(1 for d in diffs if d < 0)
        print(
            f"  {label:16s} | med HC/STC={med_hc:.1f}/{med_st:.1f} | "
            f"med STC/HC={med_st/med_hc:.3f}x | mean STC/HC={mean_st/mean_hc:.3f}x | "
            f"HC wins={wins}/5 | med(HC-STC)={median(diffs):+.1f} KB | "
            f"med_pair(STC/HC)={median(ratios):.3f}x | med_r(HC/STC)={median(hc_r):.0f}/{median(st_r):.0f}"
        )


def check_right_censored_edge() -> None:
    print("\n=== 2. EDGE-IIOTSET RIGHT-CENSORED REACH COUNTS ===")
    for name, fname in [("main", "p2_main_report.json"), ("radios", "p2_radios_report.json"), ("alpha05", "p2_alpha05_report.json"), ("rc", "p2_rc_non_iid_report.json")]:
        rep = _load(fname)
        for r in rep["rows"]:
            if r["dataset"] == "edge_iiot" and r["reached_count"] < r["n_completed"]:
                print(f"  {name} {r['radio_speed']} {r['track']} {r['variant']}: {r['reached_count']}/{r['n_completed']}")


def check_int8_3seed_blocks() -> None:
    print("\n=== 3. INT8_DL 3-SEED-BLOCK (df=2) & UNROUNDED STATS ===")
    ms = _load("p2_master_summary.json")
    id8 = ms["bidirectional_int8_dl_9pairs"]
    print("  master summary INT8-FP32 test:", id8["int8_minus_fp32_test"])
    print("  master summary matched up:", id8["matched_uplink_vs_stc_best_val_stats"])
    print("  master summary matched up+dn:", id8["matched_up_plus_down_vs_stc_best_val_stats"])
    # Check 3-seed-block df=2 matched up, matched up+dn, and test diff
    by_seed_test: dict[int, list[float]] = {13: [], 29: [], 47: []}
    by_seed_mb_u: dict[int, list[float]] = {13: [], 29: [], 47: []}
    by_seed_mb_ud: dict[int, list[float]] = {13: [], 29: [], 47: []}
    for ds in ("uci_har", "wisdm", "edge_iiot"):
        for s in (13, 29, 47):
            sf_hc = json.loads((P2 / "main" / "100kbps_tight" / "track_b_alpha0.1" / ds / "heterocomp" / f"seed_{s}" / "summary.json").read_text(encoding="utf-8"))
            si_hc = json.loads((P2 / "int8_dl" / "100kbps_tight" / "track_b_alpha0.1" / ds / "heterocomp_int8dl" / f"seed_{s}" / "summary.json").read_text(encoding="utf-8"))
            si_sb = json.loads((P2 / "int8_dl" / "100kbps_tight" / "track_b_alpha0.1" / ds / "stc_best_val_int8dl" / f"seed_{s}" / "summary.json").read_text(encoding="utf-8"))
            by_seed_test[s].append(float(si_hc["final_test_score"]) - float(sf_hc["final_test_score"]))
            # Matched uplink & up+down (INT8 HC vs INT8 SBV)
            b_u = min(int(si_hc["total_sim_bytes"]), int(si_sb["total_sim_bytes"]))
            b_ud = min(int(si_hc["total_sim_up_plus_down_bytes"]), int(si_sb["total_sim_up_plus_down_bytes"]))

            def _mb(rp: Path, field: str, bmax: int) -> float:
                v = 0.0
                for line in rp.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    if int(row[field]) <= bmax:
                        v = float(row["ema_score"])
                    else:
                        break
                return v

            def _mb_ud(rp: Path, bmax: int) -> float:
                v = 0.0
                for line in rp.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    if int(row["sim_cum_bytes"]) + int(row["sim_cum_downlink_bytes"]) <= bmax:
                        v = float(row["ema_score"])
                    else:
                        break
                return v

            rp_hc = P2 / "int8_dl" / "100kbps_tight" / "track_b_alpha0.1" / ds / "heterocomp_int8dl" / f"seed_{s}" / "round_metrics.jsonl"
            rp_sb = P2 / "int8_dl" / "100kbps_tight" / "track_b_alpha0.1" / ds / "stc_best_val_int8dl" / f"seed_{s}" / "round_metrics.jsonl"
            by_seed_mb_u[s].append(_mb(rp_hc, "sim_cum_bytes", b_u) - _mb(rp_sb, "sim_cum_bytes", b_u))
            by_seed_mb_ud[s].append(_mb_ud(rp_hc, b_ud) - _mb_ud(rp_sb, b_ud))

    for lbl, d in (("INT8-FP32 Test", by_seed_test), ("INT8 MB Up", by_seed_mb_u), ("INT8 MB Up+Dn", by_seed_mb_ud)):
        bms = [mean(d[s]) for s in (13, 29, 47)]
        m, sd = mean(bms), stdev(bms)
        t_val = m / (sd / math.sqrt(3))
        p_val = float(stats.t.sf(abs(t_val), df=2) * 2.0)
        print(f"  {lbl:16s} df=2: s13={bms[0]*100:+.3f} s29={bms[1]*100:+.3f} s47={bms[2]*100:+.3f} | mean={m*100:+.3f}pp t={t_val:+.3f} p={p_val:.4f}")


def check_max_regret_and_ci() -> None:
    print("\n=== 4. MASTER SUMMARY REGRET & STC-5% TEST CI ===")
    ms = _load("p2_master_summary.json")
    for r in ms["grand_90_cell_pairwise_clustered"]:
        if r["baseline"] == "stc_capped_gr":
            ft = r["final_test"]
            print(f"  STC-5% Test CI: [{ft['ci_low']*100:+.4f}, {ft['ci_high']*100:+.4f}] pp, mean={ft['mean_diff']*100:+.4f}, holm={ft['holm_p_value']:.4f}")
    # Also print LOSO seed 13 for stc_best_val
    for r in ms["grand_90_cell_pairwise_clustered"]:
        if r["baseline"] == "stc_best_val":
            for lrow in r["matched_val"]["leave_one_seed_out"]:
                if lrow["held_out_seed"] == 13:
                    print(f"  SBV LOSO excl. s13: mean={lrow['mean_diff']*100:+.4f} pp, p={lrow['p_value']:.4e}")


def check_dense_sign_losses() -> None:
    print("\n=== 5. DENSE-SIGN UCI-HAR TRACK B LOSS RATES (50/100/250 kbps) ===")
    for name, rad, blk in [("50k", "50kbps_extreme", "radios"), ("100k", "100kbps_tight", "main"), ("250k", "250kbps_loose", "radios")]:
        rep = _load(f"p2_{blk}_report.json")
        for r in rep["rows"]:
            if r["dataset"] == "uci_har" and r["track"] == "track_b" and r["radio_speed"] == rad and r["variant"] == "dense_sign_ef":
                print(f"  {name}: abst={r['abstained_pct']:.2f}% lost={r['lost_pct']:.2f}% waste_kb={r['wasted_kb_mean']:.1f}")


def check_flops() -> None:
    print("\n=== 6. EXACT MODEL FLOPS (configs/base.yaml) ===")
    txt = (REPO_ROOT / "configs" / "base.yaml").read_text(encoding="utf-8")
    in_models = False
    for line in txt.splitlines():
        if line.startswith("models:"):
            in_models = True
        elif in_models and line and not line[0].isspace():
            break
        if in_models:
            print(" ", line)


def main() -> None:
    check_edge_paired_b2t()
    check_right_censored_edge()
    check_int8_3seed_blocks()
    check_max_regret_and_ci()
    check_dense_sign_losses()
    check_flops()


if __name__ == "__main__":
    main()
