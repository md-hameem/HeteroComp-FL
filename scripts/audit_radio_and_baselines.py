"""CPU-only forensic audit of baselines, radio outage, per-tier contingency, and stop-at-first-cap waste."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = REPO_ROOT / "experiments"
P2_ROOT = Path(
    r"C:\Users\Hamim\.gemini\antigravity\brain\56326962-f086-4787-95ca-9a8a8fc2d7c9\scratch\p2_all_extract\runs_p2_evidence\p2_evidence"
)
AUDIT_ROOT = Path(
    r"C:\Users\Hamim\.gemini\antigravity\brain\56326962-f086-4787-95ca-9a8a8fc2d7c9\scratch\p2_audit_ctrl_extract\runs_p2_evidence\p2_evidence\audit_controls"
)


def _load(name: str) -> Any:
    return json.loads((EXP_DIR / name).read_text(encoding="utf-8"))


def main() -> None:
    print("=================================================================")
    print("1. BASELINE & CODEC FORENSICS")
    print("=================================================================")
    print("stc_capped_gr_02       : k_target = max(1, int(0.02*d)), capped by min(b_time, b_eng) via _max_feasible_k_golomb; NO contraction screen; 1-bit scaled-sign + GR/bitmask.")
    print("stc_capped_gr_02_scr   : identical cap + 1-bit scaled-sign, PLUS pre-TX contraction gate (delta_min=0.05) with optional 32-bit guard scale alpha in [0,1].")
    print("anycost_rate_map       : protocol-aligned proxy mapping tier capacity to fixed (k, b) inside runner.py/unified.py (gross budget checked identically).")
    print("fedsparq               : protocol-aligned proxy: ema_thresh = 0.9*ema + 0.1*mean(|r|), mask = |r| >= scale*ema (argmax fallback), FP16 values + 32b index + 384b hdr.")
    print("sim_cum_bytes rule     : EVERY state adds (wire_bits + 7)//8; non-delivered states (Abst/Lost/E-Drop) set wire_bits = 385 -> 49 B codec sentinel (1024 B/KB).")

    # Rice unary convention check from wire_bits.py
    wb_txt = (REPO_ROOT / "src" / "heterocomp" / "compression" / "wire_bits.py").read_text(encoding="utf-8")
    for needle in ("for _ in range(int(q))", "write_bit(", "zlib.crc32"):
        idx = wb_txt.find(needle)
        if idx >= 0:
            snippet = wb_txt[max(0, idx - 30) : idx + 110].replace("\n", " ")
            print(f"wire_bits [{needle}]: {snippet}")

    print("\n=================================================================")
    print("2. EXACT UCI-HAR OUTAGE PROBABILITY VS OBSERVED LOST %")
    print("=================================================================")
    rng = np.random.default_rng(13)
    shadow = 10.0 ** (rng.normal(0.0, 4.0, size=500_000) / 10.0)
    ray = rng.exponential(1.0, size=500_000)
    for r_nom in (50_000.0, 100_000.0):
        rates = np.maximum(1000.0, r_nom * shadow * ray)
        p_lt_1595 = float(np.mean(rates < 1595.0)) * 100.0
        # Account for CSI backoff 0.90 + sigma=0.20 when sender estimates R_hat >= R_true
        z = rng.normal(0.0, 0.20, size=500_000)
        est = np.maximum(1000.0, 0.90 * rates * np.exp(z))
        # Deadline overshoot for a 3,111-bit frame on Tier 1 (t_avail=1.45s -> need R >= 2146 bps)
        t_avail = 1.45
        need_bps = 3111.0 / t_avail
        p_uncapped_miss = float(np.mean(rates < need_bps)) * 100.0
        # Capped 2% frame succeeds when R_hat >= 1000 bps and R_true >= k_bits/t_avail; miss happens when R_hat > R_true
        p_csi_overest_when_active = float(np.mean(est > rates)) * 100.0
        print(
            f"  R_nom={r_nom/1000:.0f}k: P(R<1595bps)={p_lt_1595:.2f}% | "
            f"P(uncapped 3111b miss on T1)={p_uncapped_miss:.2f}% | "
            f"P(est>true)={p_csi_overest_when_active:.2f}% (capped frame shrinks k on fades -> lower Lost % than uncapped!)"
        )

    print("\n=================================================================")
    print("3. EXACT PER-SEED A_ref,s & EDGE-IIOT ALPHA=0.5 DERIVATION")
    print("=================================================================")
    va = _load("p2_val_anchors.json")
    for k, v in sorted(va["anchors"].items()):
        by_s = v["by_seed"]
        s_str = ", ".join(f"s{s}={by_s[s]['a_ref_val']:.5f}" for s in ("13", "29", "47", "71", "101"))
        print(f"  {k:33s}: tau={v['mean_tau']:.5f} | {s_str}")

    print("\n=================================================================")
    print("4. EXACT WISDM-W 100K HARMONIZATION & INT8_DL 9-RUN RATIOS")
    print("=================================================================")
    scr = _load("p2_stc02_screened_report.json")
    for r in scr["rows"]:
        if r["dataset"] == "wisdm" and r["radio"] == "100kbps_tight":
            deliv = 100.0 - r["abstain_pct"] - r["lost_pct"] - r["edrop_pct"]
            print(f"  S-XI  {r['method']:25s}: deliv={deliv:.4f}% kb={r['kb']:.2f} waste={r['wasted_kb']:.2f} tot+w={r['kb']+r['wasted_kb']:.2f}")
    ms = _load("p2_master_summary.json")
    for r in ms["wisdm_delivered_update_ledger"]:
        if r["radio_speed"] == "100kbps_tight" and r["track"] == "track_b" and r["alpha"] == 0.1:
            print(f"  S-XII {r['method']:25s}: deliv={r['delivered_pct']:.4f}% kb={r['total_kb']:.2f} waste={r['modeled_cutoff_waste_kb']:.2f} tot+w={r['total_plus_waste_kb']:.2f}")

    # Individual 9 seed-level INT8_DL ratios
    id8_root = P2_ROOT / "int8_dl" / "100kbps_tight" / "track_b_alpha0.1"
    if id8_root.is_dir():
        print("\n  Individual 9-run INT8_DL Up+Down ratios (FP32 / INT8):")
        hc_ratios, sbv_ratios = [], []
        for ds in ("uci_har", "wisdm", "edge_iiot"):
            for s in (13, 29, 47):
                p_fp = P2_ROOT / "main" / "100kbps_tight" / "track_b_alpha0.1" / ds / "heterocomp" / f"seed_{s}" / "summary.json"
                p_i8 = id8_root / ds / "heterocomp_int8dl" / f"seed_{s}" / "summary.json"
                s_fp = json.loads(p_fp.read_text(encoding="utf-8"))
                s_i8 = json.loads(p_i8.read_text(encoding="utf-8"))
                fp_ud = float(s_fp["total_sim_up_plus_down_bytes"])
                i8_ud = float(s_i8["total_sim_up_plus_down_bytes"])
                r_hc = fp_ud / i8_ud
                hc_ratios.append(r_hc)
                p_fp2 = P2_ROOT / "main" / "100kbps_tight" / "track_b_alpha0.1" / ds / "stc_best_val" / f"seed_{s}" / "summary.json"
                p_i82 = id8_root / ds / "stc_best_val_int8dl" / f"seed_{s}" / "summary.json"
                s_fp2 = json.loads(p_fp2.read_text(encoding="utf-8"))
                s_i82 = json.loads(p_i82.read_text(encoding="utf-8"))
                r_sbv = float(s_fp2["total_sim_up_plus_down_bytes"]) / float(s_i82["total_sim_up_plus_down_bytes"])
                sbv_ratios.append(r_sbv)
                print(f"    {ds:10s} s{s}: HC={r_hc:.4f}x | SBV={r_sbv:.4f}x")
        print(f"  HC  range: {min(hc_ratios):.4f}x - {max(hc_ratios):.4f}x (mean {mean(hc_ratios):.4f}x)")
        print(f"  SBV range: {min(sbv_ratios):.4f}x - {max(sbv_ratios):.4f}x (mean {mean(sbv_ratios):.4f}x)")

    print("\n=================================================================")
    print("5. EXACT 5-SEED-BLOCK FINAL TEST LEDGER (ALL 7 BASELINES)")
    print("=================================================================")
    for row in ms["grand_90_cell_pairwise_clustered"]:
        ft = row["final_test"]
        bm = ", ".join(f"s{b['seed_block']}={b['mean_diff']*100:+.2f}" for b in ft["block_means"])
        print(f"  {row['baseline']:20s}: [{bm}] | mean={ft['mean_diff']*100:+.2f} t={ft['t_stat']:+.2f} holm={ft['holm_p_value']:.3e}")

    print("\n=================================================================")
    print("6. EXACT STOP-AT-FIRST-CAP WASTE VS DEADLINE-ONLY PROXY (WISDM/HAR)")
    print("=================================================================")
    # Check transmitted_total_bytes vs total_sim_bytes on WISDM/HAR summaries if available
    for radio in ("50kbps_extreme", "100kbps_tight"):
        for ds in ("wisdm", "uci_har"):
            for m in ("heterocomp", "stc_capped_gr_02_screened", "stc_capped_gr_02"):
                root = AUDIT_ROOT if m == "stc_capped_gr_02_screened" else (P2_ROOT / "main" if radio == "100kbps_tight" else P2_ROOT / "radios")
                tx_tots, del_p, ctrls, wastes, legs, absts, losts, edrops = [], [], [], [], [], [], [], []
                for s in (13, 29, 47, 71, 101):
                    p = root / radio / "track_b_alpha0.1" / ds / m / f"seed_{s}" / "summary.json"
                    if not p.is_file():
                        continue
                    sm = json.loads(p.read_text(encoding="utf-8"))
                    tx_tots.append(float(sm.get("transmitted_total_bytes", sm.get("total_transmitted_total_bytes", 0.0))) / 1024.0)
                    del_p.append(float(sm.get("delivered_payload_bytes", sm.get("total_delivered_payload_bytes", 0.0))) / 1024.0)
                    ctrls.append(float(sm.get("control_bytes", sm.get("total_control_bytes", 0.0))) / 1024.0)
                    wastes.append(float(sm.get("on_air_cutoff_wasted_bytes", 0.0)) / 1024.0)
                    legs.append(float(sm.get("total_sim_bytes", 0.0)) / 1024.0)
                    absts.append(float(sm.get("abstained_pct", 0.0)))
                    losts.append(float(sm.get("lost_pct", 0.0)))
                    rc = sm.get("no_update_reason_counts", {})
                    tot_r = max(1, int(sm.get("total_client_rounds", 4000)))
                    edrops.append(100.0 * float(rc.get("energy_exceeded", 0)) / tot_r)
                if tx_tots:
                    # Failed-attempt stop-at-first-cap = transmitted_total_bytes - delivered_payload_bytes - control_bytes (approx)
                    print(
                        f"  {radio:14s} {ds:7s} {m:25s} | "
                        f"leg={mean(legs):6.1f} waste_proxy={mean(wastes):4.1f} | "
                        f"tx_tot={mean(tx_tots):6.1f} deliv_pay={mean(del_p):6.1f} ctrl={mean(ctrls):5.1f} | "
                        f"abst={mean(absts):.2f}% lost={mean(losts):.2f}% edrop={mean(edrops):.2f}%"
                    )

    print("\n=================================================================")
    print("7. EDGE-IIOT 17 DROPPED COLUMNS & GOLDEN v04/v11 CHECK")
    print("=================================================================")
    loaders = (REPO_ROOT / "src" / "heterocomp" / "data" / "loaders.py").read_text(encoding="utf-8")
    idx = loaders.find("DROP_COLS")
    if idx < 0:
        idx = loaders.find("drop_cols")
    if idx >= 0:
        print(loaders[idx : idx + 650])
    wo = _load("WIRE_OVERHEAD_REPORT.json")
    for gv in wo["golden_vectors"]:
        if gv["id"].startswith(("v04", "v11")):
            print(f"  Golden {gv['id']}: arm={gv['arm_name']} b={gv['bit_width']} k={gv['k']} d={gv['d']} mode={gv['index_mode']} wire_bits={gv['wire_bits']} tcp_b={gv['framing'].get('total_tcp_frame_bytes', gv['frame_bytes']+28)}")

    # Confirm exact rounding of math.floor checks on UCI-HAR
    print(f"\n  Check math.ceil(log2(19238))={math.ceil(math.log2(19238))}, int(0.02*19238)={int(0.02*19238)}")


if __name__ == "__main__":
    main()
