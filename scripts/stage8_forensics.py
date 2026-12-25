"""Stage 8 CPU-only code & archive forensics extractor.

Inspects extracted P2 archives under the local scratch directory (if present),
experiments/*.json, and src/heterocomp/ to print verbatim ground-truth facts
for Stage 8 manuscript and supplement closure. Zero GPU training is run.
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
SCRATCH = Path(r"C:\Users\Hamim\.gemini\antigravity\brain\56326962-f086-4787-95ca-9a8a8fc2d7c9\scratch")
P2_ALL = SCRATCH / "p2_all_extract" / "runs_p2_evidence" / "p2_evidence"
P2_AUDIT = SCRATCH / "p2_audit_ctrl_extract" / "runs_p2_evidence" / "p2_evidence"
P2_CLIP = SCRATCH / "p2_clipped_2b_extract" / "runs_p2_evidence" / "p2_evidence"


def _load(name: str) -> Any:
    return json.loads((EXP_DIR / name).read_text(encoding="utf-8"))


def check_client_logs_join() -> None:
    print("=== 1. REPLAY / CLIENT-ROUND ARCHIVE JOIN AUDIT ===")
    for label, root, block, radio, ds, method in [
        ("WISDM 50k HC", P2_ALL, "radios", "50kbps_extreme", "wisdm", "heterocomp"),
        ("WISDM 50k STC-2%", P2_ALL, "radios", "50kbps_extreme", "wisdm", "stc_capped_gr_02"),
        ("WISDM 50k STC-2%-Scr", P2_AUDIT, "audit_controls", "50kbps_extreme", "wisdm", "stc_capped_gr_02_screened"),
        ("WISDM 100k HC", P2_ALL, "main", "100kbps_tight", "wisdm", "heterocomp"),
        ("WISDM 100k STC-2%", P2_ALL, "main", "100kbps_tight", "wisdm", "stc_capped_gr_02"),
        ("WISDM 100k STC-2%-Scr", P2_AUDIT, "audit_controls", "100kbps_tight", "wisdm", "stc_capped_gr_02_screened"),
        ("UCI 50k STC-2%", P2_ALL, "radios", "50kbps_extreme", "uci_har", "stc_capped_gr_02"),
        ("UCI 100k STC-2%", P2_ALL, "main", "100kbps_tight", "uci_har", "stc_capped_gr_02"),
    ]:
        base = root / block / radio / "track_b_alpha0.1" / ds / method / "seed_13"
        if not base.is_dir():
            print(f"  {label}: MISSING {base}")
            continue
        files = sorted(p.name for p in base.iterdir())
        sm = json.loads((base / "summary.json").read_text(encoding="utf-8"))
        has_cl = (base / "client_metrics.jsonl").is_file()
        print(
            f"  {label:22s}: files={files} | has_client_metrics={has_cl} | "
            f"abst={sm.get('abstained_pct'):.2f}% lost={sm.get('lost_pct'):.2f}% edrop={sm.get('energy_drop_count')}"
        )


def check_edge_b2t_all_6() -> None:
    print("\n=== 2. EDGE-IIOTSET B2T ACROSS ALL 6 REGIMES (PER-SEED) ===")
    va = _load("p2_val_anchors.json")["anchors"]
    regimes = [
        ("Track A 100k", P2_ALL / "main" / "100kbps_tight" / "track_a" / "edge_iiot", "track_a|alpha=natural|edge_iiot"),
        ("alpha=0.5 100k", P2_ALL / "alpha05" / "100kbps_tight" / "track_b_alpha0.5" / "edge_iiot", "track_b|alpha=0.5|edge_iiot"),
        ("rc_non_iid 100k", P2_ALL / "rc_non_iid" / "100kbps_tight" / "rc_non_iid" / "edge_iiot", "rc_non_iid|alpha=0.1|edge_iiot"),
        ("alpha=0.1 50k", P2_ALL / "radios" / "50kbps_extreme" / "track_b_alpha0.1" / "edge_iiot", "track_b|alpha=0.1|edge_iiot"),
        ("alpha=0.1 100k", P2_ALL / "main" / "100kbps_tight" / "track_b_alpha0.1" / "edge_iiot", "track_b|alpha=0.1|edge_iiot"),
        ("alpha=0.1 250k", P2_ALL / "radios" / "250kbps_loose" / "track_b_alpha0.1" / "edge_iiot", "track_b|alpha=0.1|edge_iiot"),
    ]
    print("  anchor keys:", sorted(va.keys()))
    for label, base, ak in regimes:
        if ak not in va:
            matches = [k for k in va if "edge" in k and ak.split("|")[0] in k]
            ak = matches[0] if matches else ak
        tau = float(va[ak]["mean_tau"])
        print(f"  [{label}] tau={tau:.5f} (mean_a_ref={va[ak]['mean_a_ref_val']:.5f})")
        for m in ("heterocomp", "stc_capped_gr_02", "stc_best_val"):
            kbs, rnds = [], []
            for s in (13, 29, 47, 71, 101):
                rp = base / m / f"seed_{s}" / "round_metrics.jsonl"
                if not rp.is_file():
                    kbs.append(None)
                    rnds.append(None)
                    continue
                streak = 0
                hit_r = None
                hit_kb = None
                for line in rp.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    if float(row["ema_score"]) >= tau:
                        streak += 1
                    else:
                        streak = 0
                    if streak >= 2:
                        hit_r = int(row["round_idx"])
                        hit_kb = float(row["sim_cum_bytes"]) / 1024.0
                        break
                rnds.append(hit_r)
                kbs.append(hit_kb)
            valid = [x for x in kbs if x is not None]
            med = median(valid) if valid else None
            avg = mean(valid) if valid else None
            pairs = ", ".join(
                f"s{s}:r{r}/{k:.1f}" if k is not None else f"s{s}:NR"
                for s, r, k in zip((13, 29, 47, 71, 101), rnds, kbs, strict=True)
            )
            print(f"    {m:18s}: reach={len(valid)}/5 med={med if med is None else round(med, 1)} mean={avg if avg is None else round(avg, 1)} | {pairs}")


def check_edge_alpha05_tau() -> None:
    print("\n=== 3. EDGE-IIOTSET alpha=0.5 FREEZE RULE ===")
    va_all = _load("p2_val_anchors.json")["anchors"]
    ak = next(k for k in va_all if "edge" in k and "0.5" in k)
    va = va_all[ak]
    bs = va["by_seed"]
    raw_a = [bs[str(s)]["a_ref_val"] for s in (13, 29, 47, 71, 101)]
    raw_tau = [bs[str(s)].get("tau", bs[str(s)].get("tau_target")) for s in (13, 29, 47, 71, 101)]
    print("  by_seed keys      :", list(bs["13"].keys()))
    print("  by_seed a_ref_val :", raw_a)
    print("  by_seed tau_target:", raw_tau)
    print("  mean(a_ref_val)   :", f"{mean(raw_a):.8f}")
    print("  mean(a_ref_val)-0.02:", f"{mean(raw_a) - 0.02:.8f}")
    print("  mean(tau_target)  :", f"{mean(raw_tau):.8f}")
    print("  stored mean_tau   :", f"{va['mean_tau']:.8f}")
    # Check sensitivity at 0.370158
    t_new = mean(raw_a) - 0.02
    base = P2_ALL / "alpha05" / "100kbps_tight" / "track_b_alpha0.5" / "edge_iiot"
    diffs = 0
    for m in ("heterocomp", "stc_capped_gr_02", "stc_best_val"):
        for s in (13, 29, 47, 71, 101):
            rp = base / m / f"seed_{s}" / "round_metrics.jsonl"
            if not rp.is_file():
                continue
            rows = [json.loads(x) for x in rp.read_text(encoding="utf-8").splitlines()]
            def _hit(t: float, _rows: list[dict[str, Any]] = rows) -> int | None:
                st = 0
                for row in _rows:
                    st = st + 1 if float(row["ema_score"]) >= t else 0
                    if st >= 2:
                        return int(row["round_idx"])
                return None
            h_old = _hit(va["mean_tau"])
            h_new = _hit(t_new)
            if h_old != h_new:
                diffs += 1
                print(f"    DIFF at {m} s{s}: old={h_old} vs new={h_new}")
    print(f"  Sensitivity crossings changed at {t_new:.6f}: {diffs}")


def check_regret_maximizers() -> None:
    print("\n=== 4. REGRET MAXIMIZER CELLS (p2_master_summary.json) ===")
    ms = _load("p2_master_summary.json")
    for k, v in ms["grand_90_cell_minimax_regret"].items():
        print(f"  {k:20s}: {v}")


def check_stc_scr_5seed_blocks() -> None:
    print("\n=== 5. STC-2%-SCR 5-SEED-BLOCK LEDGER (6 strata/seed, df=4) ===")
    scr = _load("p2_stc02_screened_report.json")
    print("  keys:", list(scr.keys()))
    if "rows" in scr:
        print("  n_rows:", len(scr["rows"]))
    # Compute exact 5-seed block diff directly from extracted archives
    pairs_val: dict[int, list[float]] = {s: [] for s in (13, 29, 47, 71, 101)}
    pairs_test: dict[int, list[float]] = {s: [] for s in (13, 29, 47, 71, 101)}
    pairs_mb: dict[int, list[float]] = {s: [] for s in (13, 29, 47, 71, 101)}
    for radio, blk in (("50kbps_extreme", "radios"), ("100kbps_tight", "main")):
        for ds in ("uci_har", "wisdm", "edge_iiot"):
            for s in (13, 29, 47, 71, 101):
                p_hc = P2_ALL / blk / radio / "track_b_alpha0.1" / ds / "heterocomp" / f"seed_{s}"
                p_sc = P2_AUDIT / "audit_controls" / radio / "track_b_alpha0.1" / ds / "stc_capped_gr_02_screened" / f"seed_{s}"
                sh = json.loads((p_hc / "summary.json").read_text(encoding="utf-8"))
                ss = json.loads((p_sc / "summary.json").read_text(encoding="utf-8"))
                pairs_val[s].append(float(sh["final_val_score"]) - float(ss["final_val_score"]))
                pairs_test[s].append(float(sh["final_test_score"]) - float(ss["final_test_score"]))
                b_pair = min(int(sh["total_sim_bytes"]), int(ss["total_sim_bytes"]))
                def _mb(rp: Path, bmax: int) -> float:
                    val = 0.0
                    for line in rp.read_text(encoding="utf-8").splitlines():
                        row = json.loads(line)
                        if int(row["sim_cum_bytes"]) <= bmax:
                            val = float(row["ema_score"])
                        else:
                            break
                    return val
                pairs_mb[s].append(_mb(p_hc / "round_metrics.jsonl", b_pair) - _mb(p_sc / "round_metrics.jsonl", b_pair))
    for lbl, d in (("MB Val", pairs_mb), ("Final Test", pairs_test), ("Final Val", pairs_val)):
        bmeans = [mean(d[s]) for s in (13, 29, 47, 71, 101)]
        m = mean(bmeans)
        sd = stdev(bmeans)
        t_stat = m / (sd / math.sqrt(5))
        p_val = float(stats.t.sf(abs(t_stat), df=4) * 2.0)
        b_str = " ".join(f"s{s}:{mean(d[s])*100:+.4f}" for s in (13, 29, 47, 71, 101))
        print(f"  {lbl:10s}: {b_str} | mean={m*100:+.4f}pp t={t_stat:+.4f} p={p_val:.4e}")


def check_int8_9rows() -> None:
    print("\n=== 6. INT8 DOWNLINK 9 SEED-LEVEL ROWS (HC & STC-Best-Val) ===")
    for method in ("heterocomp", "stc_best_val"):
        print(f"  [{method}]")
        for ds in ("uci_har", "wisdm", "edge_iiot"):
            for s in (13, 29, 47):
                pf = P2_ALL / "main" / "100kbps_tight" / "track_b_alpha0.1" / ds / method / f"seed_{s}" / "summary.json"
                pi = P2_ALL / "int8_dl" / "100kbps_tight" / "track_b_alpha0.1" / ds / f"{method}_int8dl" / f"seed_{s}" / "summary.json"
                if not pf.is_file() or not pi.is_file():
                    print(f"    {ds} s{s}: MISSING ({pf.is_file()}, {pi.is_file()})")
                    continue
                sf = json.loads(pf.read_text(encoding="utf-8"))
                si = json.loads(pi.read_text(encoding="utf-8"))
                f_u = sf["total_sim_bytes"] / 1024.0
                f_d = sf.get("total_downlink_bytes", 0) / 1024.0
                i_u = si["total_sim_bytes"] / 1024.0
                i_d = si.get("total_downlink_bytes", 0) / 1024.0
                rat = (f_u + f_d) / (i_u + i_d) if (i_u + i_d) > 0 else 0.0
                print(
                    f"    {ds:9s} s{s}: FP32 U={f_u:7.1f} D={f_d:8.1f} | "
                    f"INT8 U={i_u:7.1f} D={i_d:7.1f} | ratio={rat:.3f}x | "
                    f"Test F={sf['final_test_score']:.4f} I={si['final_test_score']:.4f}"
                )


def check_stc_best_val_grid() -> None:
    print("\n=== 7. STC-BEST-VAL ARCHIVE CHECK ===")
    sb = _load("stc_best_val_frozen.json")
    print("  top keys:", list(sb.keys()))
    for k, v in sb["selected"].items():
        print(f"  {k}: arm={v['arm_tag']} val={v['final_val_score']:.4f} keys={list(v.keys())}")
    for k in ("all_candidates", "grid", "candidates"):
        if k in sb:
            print(f"  has {k}: len={len(sb[k])}")


def check_edge_leak_audit() -> None:
    print("\n=== 8. EDGE LEAK AUDIT METADATA ===")
    ela = _load("edge_leak_audit.json")
    print("  keys:", list(ela.keys()))
    for k in ("dedup_removed", "unique_rows", "rows_after_dedup", "dropped_columns", "conflicting_label_rows", "canary_gnb_46f_before", "canary_gnb_46f_after", "mixed_absence_cols_before_count", "mixed_absence_cols_after_count"):
        if k in ela:
            print(f"  {k}: {ela[k]}")
    if "top5_before" in ela:
        print("  top5_before[0]:", ela["top5_before"][0])


def main() -> None:
    check_client_logs_join()
    check_edge_b2t_all_6()
    check_edge_alpha05_tau()
    check_regret_maximizers()
    check_stc_scr_5seed_blocks()
    check_int8_9rows()
    check_stc_best_val_grid()
    check_edge_leak_audit()


if __name__ == "__main__":
    main()
