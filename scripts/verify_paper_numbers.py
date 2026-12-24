"""Programmatic reconciliation of every headline number cited in paper/main.tex & supplement.tex."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = REPO_ROOT / "experiments"


def _load(name: str) -> Any:
    return json.loads((EXP_DIR / name).read_text(encoding="utf-8"))


def main() -> None:
    ms = _load("p2_master_summary.json")
    mr = _load("p2_main_report.json")
    rr = _load("p2_radios_report.json")
    ab = _load("p2_ablations_report.json")
    cb = _load("p2_clipped_2b_report.json")
    cs = _load("CLIPPED_2B_SNAPSHOT.json")
    scr = _load("p2_stc02_screened_report.json")
    wo = _load("WIRE_OVERHEAD_REPORT.json")
    hil = _load("esp32s3_hil_log.json")

    print("=== 1. ORCID CHECK (forbid deprecated Hamim ORCID; require all 4 confirmed ORCIDs) ===")
    bad_hits: list[str] = []
    forbidden_orcid = "0000-0002" + "-2503" + "-4202"
    forbidden_tail = "2503" + "-4202"
    for p in REPO_ROOT.rglob("*"):
        if ".git" in p.parts or ".venv" in p.parts or p.suffix in {".pdf", ".png", ".gz", ".zip", ".pyc"}:
            continue
        if p.name == "verify_paper_numbers.py":
            continue
        if p.is_file():
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if forbidden_orcid in txt or forbidden_tail in txt:
                bad_hits.append(str(p.relative_to(REPO_ROOT)))
    print(f"bad_orcid_hits: {len(bad_hits)} {bad_hits}")
    required_orcids = (
        "0009-0000-9034-9027",  # Mohammad Hamim
        "0009-0000-8415-0716",  # Nurul Hakim Asif
        "0009-0008-5169-9604",  # Bishal Poudel
        "0009-0007-7881-5663",  # Vaskar Biswas
    )
    main_tex = (REPO_ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    supp_tex = (REPO_ROOT / "paper" / "supplement.tex").read_text(encoding="utf-8")
    missing_main = [o for o in required_orcids if o not in main_tex]
    missing_supp = [o for o in required_orcids if o not in supp_tex]
    print(f"missing_required_orcids: main={missing_main}, supplement={missing_supp}")

    print("\n=== 2. CLUSTERED n=5 PRIMARY INFERENCE (Holm-Bonferroni) ===")
    for row in ms["grand_90_cell_pairwise_clustered"]:
        mv = row["matched_val"]
        ft = row["final_test"]
        print(
            f"{row['baseline']:20s} n={row['n_cells']:2d} | "
            f"MB={mv['mean_diff']*100:+6.2f}±{mv['sd']*100:.2f}pp (t={mv['t_stat']:+6.2f}, p={mv['p_value']:.3e}, holm={mv['holm_p_value']:.3e}) | "
            f"Test={ft['mean_diff']*100:+6.2f}±{ft['sd']*100:.2f}pp (p={ft['p_value']:.3e}, holm={ft['holm_p_value']:.3e})"
        )

    print("\n=== 3. MINIMAX REGRET (90 cells) ===")
    for k, v in ms["grand_90_cell_minimax_regret"].items():
        print(f"{k:20s}: mean={v['mean_regret']:+.4f}, max={v['max_regret']:+.4f}")

    print("\n=== 4. DISCREPANCY (a): rd_lam32_noef & ablations ===")
    for row in ms["component_ablations_9pairs"]:
        print(
            f"{row['variant']:20s}: full-var Test={row['full_minus_variant_test_mean']*100:+.2f}pp (p={row['full_minus_variant_test_p']:.4f}) | "
            f"Val={row['full_minus_variant_val_mean']*100:+.2f}pp | "
            f"1b%={row['variant_bit_1_pct_mean']:.1f} (full {row['full_bit_1_pct_mean']:.1f}) | "
            f"KB={row['variant_kb_mean']:.1f} (full {row['full_kb_mean']:.1f}) | "
            f"Abst%={row['variant_abstained_pct_mean']:.2f}"
        )
    print("  [Check p2_ablations_report.json rows for matched_val_ema_mean on rd_lam32_noef vs heterocomp:]")
    for ds in ("uci_har", "wisdm", "edge_iiot"):
        sub = {r["variant"]: r for r in ab["rows"] if r["dataset"] == ds}
        hc = sub.get("heterocomp", {})
        nf = sub.get("rd_lam32_noef", {})
        print(
            f"    {ds:10s}: hc_val={hc.get('val_ema_mean')} noef_val={nf.get('val_ema_mean')} | "
            f"hc_mb={hc.get('matched_val_ema_mean')} noef_mb={nf.get('matched_val_ema_mean')} | "
            f"hc_test={hc.get('test_mean')} noef_test={nf.get('test_mean')}"
        )

    print("\n=== 5. DISCREPANCY (b): WISDM-W Track B stc_02 & heterocomp reach across radios ===")
    for label, rep in [("100k (main)", mr), ("50k/250k (radios)", rr)]:
        for r in rep["rows"]:
            if r["dataset"] == "wisdm" and r["track"] == "track_b" and r["variant"] in {"heterocomp", "stc_capped_gr_02"}:
                print(
                    f"  {label:18s} {r['radio_speed']:15s} {r['variant']:18s} | "
                    f"tau={r['tau']:.4f} reach={r['reached_count']}/{r['n_completed']} "
                    f"val={r['val_ema_mean']:.4f} test={r['test_mean']:.4f} "
                    f"b2t={r['b2t_status']} ({r['b2t_median_kb']})"
                )

    print("\n=== 6. DISCREPANCY (c): int8_dl compression ratio ===")
    id8 = ms["bidirectional_int8_dl_9pairs"]
    print(
        f"  int8_dl ratio: mean={id8['up_plus_down_ratio_mean']:.4f}x, "
        f"min={id8['up_plus_down_ratio_min']:.4f}x, max={id8['up_plus_down_ratio_max']:.4f}x"
    )
    print(
        f"  int8-fp32 test: {id8['int8_minus_fp32_test']['mean']*100:+.2f}pp (p={id8['int8_minus_fp32_test']['p_value']:.4f})"
    )
    print(
        f"  matched uplink vs stc_best_val: {id8['matched_uplink_vs_stc_best_val_wins']}/9, "
        f"{id8['matched_uplink_vs_stc_best_val_stats']['mean']*100:+.2f}pp (p={id8['matched_uplink_vs_stc_best_val_stats']['p_value']:.4f})"
    )
    print(
        f"  matched up+down vs stc_best_val: {id8['matched_up_plus_down_vs_stc_best_val_wins']}/9, "
        f"{id8['matched_up_plus_down_vs_stc_best_val_stats']['mean']*100:+.2f}pp (p={id8['matched_up_plus_down_vs_stc_best_val_stats']['p_value']:.4f})"
    )

    print("\n=== 7. CLIPPED-2B (Unclip - Clip) ===")
    cp = cb["pooled_9pairs"]
    print(
        f"  2b: {cp['unclip_sp2b_mean']:.2f}% -> {cp['clip_sp2b_mean']:.2f}% ({cp['sp2b_collapse_factor']:.2f}x drop) | "
        f"4b: {cp['unclip_sp4b_mean']:.2f}% -> {cp['clip_sp4b_mean']:.2f}% ({cp['sp4b_spillover_factor']:.2f}x spillover)"
    )
    print(
        f"  Val EMA diff: {cp['val_ema_diff']['mean']*100:+.2f}pp (p={cp['val_ema_diff']['p_value']:.4f}) | "
        f"MB_sim diff: {cp['mb_sim_val_diff']['mean']*100:+.2f}pp ({cp['mb_wins']}/9, p={cp['mb_sim_val_diff']['p_value']:.4f}) | "
        f"Test diff: {cp['final_test_diff']['mean']*100:+.2f}pp (p={cp['final_test_diff']['p_value']:.4f})"
    )
    print(f"  Snapshot edge_single_spike_100: unclip delta={cs['rows'][0]['unclipped']['realized_delta']:.5f}, full delta={cs['rows'][0]['full_vector_q999']['realized_delta']:.5f}")

    print("\n=== 8. SCREENED CONTROL (30 runs) ===")
    hv = scr["hc_vs_screened_val"]
    ht = scr["hc_vs_screened_test"]
    print(f"  HC vs stc_02_screened: MB {hv['wins']}/30 ({hv['mean']*100:+.2f}pp, p={hv['p_value']:.4f}) | Test {ht['wins']}/30 ({ht['mean']*100:+.2f}pp, p={ht['p_value']:.4f})")

    print("\n=== 9. GOLDEN VECTORS & HIL ===")
    print(f"  Golden vectors: {len(wo['golden_vectors'])}, all_passed={all(g['all_checks_passed'] for g in wo['golden_vectors'])}")
    print(f"  HIL: client_kind={hil['client_kind']}, physical_hardware_verified={hil['physical_hardware_verified']}")
    print(f"  HIL server keys: {list(hil['server'].keys())}")

    print("\n=== 10. BYTE RATIOS (from grand_90_cell_pairwise) ===")
    for r in ms["grand_90_cell_pairwise"]:
        print(f"  {r['baseline']:20s}: wins={r['matched_val_wins']}/{r['n_cells']} | keys={list(r.keys())}")


if __name__ == "__main__":
    main()
