"""Stage 8 forensics part 2: rc_non_iid B2T, INT8_DL 9 rows, and exact regret maximizers."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = REPO_ROOT / "experiments"
P2 = Path(r"C:\Users\Hamim\.gemini\antigravity\brain\56326962-f086-4787-95ca-9a8a8fc2d7c9\scratch\p2_all_extract\runs_p2_evidence\p2_evidence")


def main() -> None:
    print("=== A. rc_non_iid EXACT PATH & EDGE B2T ===")
    rc_dir = P2 / "rc_non_iid" / "100kbps_tight"
    sub = sorted(p.name for p in rc_dir.iterdir())
    print("  rc_non_iid subdirs:", sub)
    edge_rc = rc_dir / sub[0] / "edge_iiot"
    va = json.loads((EXP_DIR / "p2_val_anchors.json").read_text(encoding="utf-8"))["anchors"]
    tau_rc = float(va["rc_non_iid|alpha=0.1|edge_iiot"]["mean_tau"])
    print(f"  tau_rc={tau_rc:.5f}")
    for m in ("heterocomp", "stc_capped_gr_02", "stc_best_val"):
        kbs, rnds = [], []
        for s in (13, 29, 47, 71, 101):
            rp = edge_rc / m / f"seed_{s}" / "round_metrics.jsonl"
            st, hr, hk = 0, None, None
            for line in rp.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                st = st + 1 if float(row["ema_score"]) >= tau_rc else 0
                if st >= 2:
                    hr, hk = int(row["round_idx"]), float(row["sim_cum_bytes"]) / 1024.0
                    break
            rnds.append(hr)
            kbs.append(hk)
        valid = [x for x in kbs if x is not None]
        pairs = ", ".join(f"s{s}:r{r}/{k:.1f}" for s, r, k in zip((13, 29, 47, 71, 101), rnds, kbs, strict=True))
        print(f"  {m:18s}: reach={len(valid)}/5 med={median(valid):.1f} | {pairs}")

    print("\n=== B. INT8_DL 9 SEED-LEVEL ROWS ===")
    for m in ("heterocomp", "stc_best_val"):
        print(f"  [{m}]")
        ratios = []
        for ds in ("uci_har", "wisdm", "edge_iiot"):
            for s in (13, 29, 47):
                sf = json.loads((P2 / "main" / "100kbps_tight" / "track_b_alpha0.1" / ds / m / f"seed_{s}" / "summary.json").read_text(encoding="utf-8"))
                si = json.loads((P2 / "int8_dl" / "100kbps_tight" / "track_b_alpha0.1" / ds / f"{m}_int8dl" / f"seed_{s}" / "summary.json").read_text(encoding="utf-8"))
                fu, fd = sf["total_sim_bytes"] / 1024.0, sf["total_sim_downlink_bytes"] / 1024.0
                iu, id_ = si["total_sim_bytes"] / 1024.0, si["total_sim_downlink_bytes"] / 1024.0
                rat = (fu + fd) / (iu + id_)
                ratios.append(rat)
                tf, ti = sf["final_test_score"], si["final_test_score"]
                print(f"    {ds:9s} s{s}: FP32({fu:6.1f}+{fd:7.1f}) INT8({iu:6.1f}+{id_:6.1f}) ratio={rat:.3f}x Test F={tf:.4f} I={ti:.4f}")
        print(f"    -> min={min(ratios):.3f}x max={max(ratios):.3f}x mean={sum(ratios)/len(ratios):.3f}x")

    print("\n=== C. MAX REGRET MAXIMIZER CELLS (90 cells over S_ref) ===")
    s_ref = ("heterocomp", "stc_best_val", "topk2_capped_gr_05", "stc_capped_gr_02")
    blocks = [
        ("main", "100kbps_tight", "track_a"),
        ("main", "100kbps_tight", "track_b_alpha0.1"),
        ("radios", "50kbps_extreme", "track_b_alpha0.1"),
        ("radios", "250kbps_loose", "track_b_alpha0.1"),
        ("alpha05", "100kbps_tight", "track_b_alpha0.5"),
        ("rc_non_iid", "100kbps_tight", sub[0]),
    ]
    worst = {m: (-1.0, None) for m in s_ref}
    for blk, radio, trk in blocks:
        for ds in ("uci_har", "wisdm", "edge_iiot"):
            for s in (13, 29, 47, 71, 101):
                sums = {
                    m: json.loads((P2 / blk / radio / trk / ds / m / f"seed_{s}" / "summary.json").read_text(encoding="utf-8"))
                    for m in s_ref
                }
                b_ref = min(int(sums[m]["total_sim_bytes"]) for m in s_ref)
                vals: dict[str, float] = {}
                for m in s_ref:
                    rp = P2 / blk / radio / trk / ds / m / f"seed_{s}" / "round_metrics.jsonl"
                    v = 0.0
                    for line in rp.read_text(encoding="utf-8").splitlines():
                        row = json.loads(line)
                        if int(row["sim_cum_bytes"]) <= b_ref:
                            v = float(row["ema_score"])
                        else:
                            break
                    vals[m] = v
                best_v = max(vals.values())
                best_m = max(vals, key=lambda k: vals[k])
                for m in s_ref:
                    reg = best_v - vals[m]
                    if reg > worst[m][0]:
                        worst[m] = (reg, (blk, radio, trk, ds, s, best_m, best_v, vals[m], b_ref / 1024.0))
    for m in s_ref:
        reg, info = worst[m]
        print(f"  {m:20s}: max_reg={reg:.5f} at {info}")


if __name__ == "__main__":
    main()
