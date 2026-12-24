# Protocol v7 P2 Master Summary (`633 / 633` Test Runs)

- **Total Verified Runs:** **633** (`main`: 240, `radios`: 150, `alpha05`: 120, `rc_non_iid`: 60, `ablations`: 45, `int8_dl`: 18)
- **Frozen References:** `experiments/p2_val_anchors.json`, `experiments/p2_centralized_val_ref.json`, `experiments/stc_best_val_frozen.json`
- **Inference Caveat:** The 90-cell bootstrap CIs in Section 1 are **nominal** (they ignore within-seed clustering). Primary inference is the `n=5` independent seed-block cluster analysis in Section 2 (Holm-Bonferroni adjusted across baselines).

## 1. Grand 90-Cell Cross-Regime Table (`main` + `radios` + `alpha05` + `rc_non_iid` = `570` Runs; Nominal CIs)

| Baseline Comparator | Cells | Matched-Byte Val Wins | Mean Diff (pp) | Nominal Bootstrap 95% CI (pp) | Paired `t` `p` | Final Test Wins | Final Test Diff (pp) | Test `p` |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `stc_best_val` | 90 | **72/90** | +2.82 | [+2.23, +3.41] | 1.58e-14 | 27/90 | -1.02 | 1.31e-07 |
| `topk2_capped_gr_05` | 90 | **79/90** | +2.57 | [+2.15, +2.99] | 8.12e-20 | 25/90 | -1.01 | 7.95e-08 |
| `stc_capped_gr_02` | 90 | **34/90** | -0.55 | [-0.84, -0.28] | 1.89e-04 | 55/90 | +0.17 | 1.96e-01 |
| `stc_capped_gr` | 45 | **36/45** | +1.97 | [+1.41, +2.55] | 2.75e-08 | 15/45 | -0.73 | 1.98e-02 |
| `dense_sign_ef` | 75 | **74/75** | +8.16 | [+7.04, +9.34] | 5.28e-22 | 39/75 | +0.02 | 9.36e-01 |
| `anycost_rate_map` | 45 | **45/45** | +10.65 | [+8.84, +12.47] | 7.73e-15 | 20/45 | -0.61 | 9.82e-02 |
| `fedsparq` | 45 | **45/45** | +30.17 | [+26.56, +33.95] | 9.08e-20 | 33/45 | +4.93 | 1.75e-04 |

### Pooled Minimax Regret Across All `90` Cells (`regret = max_static - method` at 4-Way Common Bytes)

| Method | Cells | Mean Regret | Max (Worst-Case) Regret |
|---|---:|---:|---:|
| `heterocomp` | 90 | +0.0076 | +0.0376 |
| `stc_best_val` | 90 | +0.0275 | +0.0886 |
| `topk2_capped_gr_05` | 90 | +0.0291 | +0.0703 |
| `stc_capped_gr_02` | 90 | +0.0021 | +0.0281 |

## 2. Seed-Block Clustered Inference (Primary; `n=5` Independent Seed Blocks `[13, 29, 47, 71, 101]`)

Each seed block averages `18` cells (`6` regimes × `3` datasets) into one independent block mean. Reported `t`/`p` are two-sided paired t-tests on the `5` block means (`df=4`); Holm-Bonferroni adjusts across the `7` baselines within each metric family. (Nominal 90-cell CIs in Section 1 ignore this clustering.)

| Baseline | Val Block Means (pp) | Val Mean±SD (pp) | Val `t` | Val `p` | Val Holm `p` | Test Block Means (pp) | Test Mean±SD (pp) | Test `t` | Test `p` | Test Holm `p` |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `stc_best_val` | +2.84, +2.18, +2.68, +3.09, +3.30 | +2.82 ± 0.43 | +14.77 | 1.22e-04 | 4.89e-04 | -1.01, -1.36, -0.89, -1.06, -0.78 | -1.02 ± 0.22 | -10.32 | 4.98e-04 | 2.99e-03 |
| `topk2_capped_gr_05` | +2.65, +2.35, +2.36, +2.96, +2.55 | +2.57 ± 0.25 | +23.06 | 2.10e-05 | 1.05e-04 | -0.89, -1.21, -1.04, -1.04, -0.88 | -1.01 ± 0.13 | -17.15 | 6.78e-05 | 4.75e-04 |
| `stc_capped_gr_02` | -0.20, -0.36, -0.74, -0.84, -0.62 | -0.55 ± 0.26 | -4.69 | 9.36e-03 | 9.36e-03 | +0.54, -0.18, +0.05, +0.84, -0.39 | +0.17 ± 0.51 | +0.75 | 4.94e-01 | 9.88e-01 |
| `stc_capped_gr` | +2.39, +2.07, +2.02, +1.66, +1.72 | +1.97 ± 0.30 | +14.77 | 1.22e-04 | 4.89e-04 | -0.64, -0.94, -1.25, +0.24, -1.06 | -0.73 ± 0.59 | -2.78 | 4.98e-02 | 1.99e-01 |
| `dense_sign_ef` | +9.78, +7.25, +7.36, +10.15, +6.23 | +8.16 ± 1.71 | +10.64 | 4.42e-04 | 8.85e-04 | +0.67, +0.55, -0.54, +0.52, -1.08 | +0.02 ± 0.79 | +0.07 | 9.48e-01 | 9.88e-01 |
| `anycost_rate_map` | +11.10, +10.78, +9.79, +11.90, +9.66 | +10.65 ± 0.94 | +25.44 | 1.42e-05 | 8.50e-05 | -0.46, -0.46, -1.51, +0.21, -0.85 | -0.61 ± 0.63 | -2.19 | 9.40e-02 | 2.82e-01 |
| `fedsparq` | +29.03, +28.70, +30.05, +34.21, +28.87 | +30.17 ± 2.32 | +29.11 | 8.29e-06 | 5.80e-05 | +9.02, +4.58, +3.33, +3.63, +4.11 | +4.93 ± 2.34 | +4.72 | 9.15e-03 | 4.58e-02 |

### Seed-Block Leave-One-Out Sensitivity

| Baseline | Metric | Leave-One-Seed Mean Range (pp) | Leave-One-Seed max `p` | Leave-One-Dataset Mean Range (pp) | Leave-One-Dataset max `p` |
|---|---|---|---:|---|---:|
| `stc_best_val` | Matched Val | +2.70 to +2.98 | 1.44e-03 | +1.45 to +4.21 | 6.61e-03 |
| `stc_best_val` | Final Test | -1.08 to -0.94 | 4.14e-03 | -1.47 to -0.27 | 5.28e-02 |
| `topk2_capped_gr_05` | Matched Val | +2.48 to +2.63 | 3.78e-04 | +1.91 to +3.49 | 1.44e-03 |
| `topk2_capped_gr_05` | Final Test | -1.04 to -0.96 | 9.24e-04 | -1.36 to -0.35 | 1.00e-01 |
| `stc_capped_gr_02` | Matched Val | -0.64 to -0.48 | 3.78e-02 | -0.78 to -0.32 | 2.03e-01 |
| `stc_capped_gr_02` | Final Test | +0.00 to +0.31 | 9.83e-01 | +0.07 to +0.26 | 8.06e-01 |
| `stc_capped_gr` | Matched Val | +1.86 to +2.05 | 1.44e-03 | +1.35 to +2.74 | 1.61e-03 |
| `stc_capped_gr` | Final Test | -0.97 to -0.60 | 1.38e-01 | -1.32 to +0.15 | 6.44e-01 |
| `dense_sign_ef` | Matched Val | +7.66 to +8.64 | 3.16e-03 | +7.13 to +9.09 | 2.09e-03 |
| `dense_sign_ef` | Final Test | -0.14 to +0.30 | 8.29e-01 | -0.57 to +0.61 | 9.44e-01 |
| `anycost_rate_map` | Matched Val | +10.33 to +10.89 | 2.85e-04 | +8.35 to +12.12 | 8.14e-05 |
| `anycost_rate_map` | Final Test | -0.82 to -0.39 | 2.15e-01 | -1.08 to +0.19 | 4.36e-01 |
| `fedsparq` | Matched Val | +29.16 to +30.54 | 1.90e-04 | +26.83 to +35.61 | 3.67e-05 |
| `fedsparq` | Final Test | +3.91 to +5.34 | 3.34e-02 | +3.82 to +5.86 | 5.73e-02 |

## 3. Delivered-Update & Transmitted-Bytes Ledger (All `6` WISDM Strata)

| Regime | Method | Runs | Delivered % | Abstain % | Lost % | E-Drop % | Total KB | Modeled Cutoff Waste KB | Total+Waste KB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Track A (100kbps) | `heterocomp` | 5 | 96.63% | 2.36% | 0.13% | 0.88% | 648.5 | 0.8 | 649.3 |
| Track A (100kbps) | `stc_capped_gr_02` | 5 | 97.89% | 0.00% | 0.85% | 1.26% | 638.1 | 3.9 | 642.1 |
| Track A (100kbps) | `stc_best_val` | 5 | 96.52% | 0.00% | 1.00% | 2.48% | 1189.0 | 5.5 | 1194.5 |
| Track A (100kbps) | `topk2_capped_gr_05` | 5 | 96.07% | 0.00% | 1.22% | 2.72% | 1337.4 | 7.0 | 1344.3 |
| alpha=0.5 (100kbps) | `heterocomp` | 5 | 97.00% | 1.84% | 0.18% | 0.97% | 1109.2 | 2.0 | 1111.3 |
| alpha=0.5 (100kbps) | `stc_capped_gr_02` | 5 | 97.87% | 0.00% | 0.88% | 1.25% | 1067.1 | 6.8 | 1074.0 |
| alpha=0.5 (100kbps) | `stc_best_val` | 5 | 95.73% | 0.00% | 1.23% | 3.04% | 2689.6 | 13.7 | 2703.3 |
| alpha=0.5 (100kbps) | `topk2_capped_gr_05` | 5 | 96.31% | 0.00% | 1.27% | 2.41% | 2242.9 | 12.1 | 2254.9 |
| alpha=0.1 (100kbps) | `heterocomp` | 5 | 97.16% | 1.67% | 0.17% | 1.02% | 1116.0 | 1.7 | 1117.6 |
| alpha=0.1 (100kbps) | `stc_capped_gr_02` | 5 | 97.86% | 0.00% | 0.88% | 1.26% | 1069.2 | 6.8 | 1076.1 |
| alpha=0.1 (100kbps) | `stc_best_val` | 5 | 95.72% | 0.00% | 1.23% | 3.04% | 2693.5 | 13.8 | 2707.3 |
| alpha=0.1 (100kbps) | `topk2_capped_gr_05` | 5 | 96.31% | 0.00% | 1.28% | 2.41% | 2246.8 | 12.1 | 2259.0 |
| rc_non_iid (100kbps) | `heterocomp` | 5 | 96.92% | 1.93% | 0.17% | 0.98% | 1114.3 | 1.9 | 1116.2 |
| rc_non_iid (100kbps) | `stc_capped_gr_02` | 5 | 97.87% | 0.00% | 0.88% | 1.26% | 1068.4 | 6.8 | 1075.3 |
| rc_non_iid (100kbps) | `stc_best_val` | 5 | 95.73% | 0.00% | 1.23% | 3.04% | 2692.3 | 13.7 | 2706.0 |
| rc_non_iid (100kbps) | `topk2_capped_gr_05` | 5 | 96.31% | 0.00% | 1.28% | 2.41% | 2245.7 | 12.1 | 2257.9 |
| 50kbps_extreme (alpha=0.1) | `heterocomp` | 5 | 94.38% | 3.40% | 0.39% | 1.83% | 1082.5 | 3.9 | 1086.4 |
| 50kbps_extreme (alpha=0.1) | `stc_capped_gr_02` | 5 | 95.79% | 0.00% | 1.88% | 2.33% | 1038.0 | 14.6 | 1052.6 |
| 50kbps_extreme (alpha=0.1) | `stc_best_val` | 5 | 92.52% | 0.00% | 2.51% | 4.97% | 2497.3 | 27.2 | 2524.5 |
| 50kbps_extreme (alpha=0.1) | `topk2_capped_gr_05` | 5 | 93.22% | 0.00% | 2.62% | 4.16% | 2106.1 | 24.7 | 2130.8 |
| 250kbps_loose (alpha=0.1) | `heterocomp` | 5 | 98.92% | 0.69% | 0.03% | 0.36% | 1139.5 | 0.4 | 1139.9 |
| 250kbps_loose (alpha=0.1) | `stc_capped_gr_02` | 5 | 99.23% | 0.00% | 0.28% | 0.49% | 1091.2 | 2.8 | 1094.0 |
| 250kbps_loose (alpha=0.1) | `stc_best_val` | 5 | 98.28% | 0.00% | 0.40% | 1.33% | 2844.6 | 4.9 | 2849.5 |
| 250kbps_loose (alpha=0.1) | `topk2_capped_gr_05` | 5 | 98.47% | 0.00% | 0.43% | 1.10% | 2347.6 | 4.9 | 2352.5 |

_Ledger note:_ Archived Protocol v7 rows predating the explicit pre-TX/in-flight ledger use `Delivered % = 100 - no_update_pct`, `Total KB = total_sim_bytes / 1024`, and modeled cutoff waste from `on_air_cutoff_wasted_bytes / 1024` (`ledger_fields_source = backward_compatible_fallback`).

## 4. Monotonic Online Precision Escalation (`heterocomp` Mean Bit-Width Mix)

| Regime | Runs | `1-bit` % | `2-bit` % | `4-bit` % | `No-Update` % | Active Multi-Bit (`2b+4b`) % | Mean Total KB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Track A (100kbps) | 15 | 91.42% | 6.18% | 0.32% | 2.07% | 6.64% | 535.8 |
| alpha=0.5 (100kbps) | 15 | 78.17% | 18.76% | 1.32% | 1.75% | 20.43% | 1450.3 |
| alpha=0.1 (100kbps) | 15 | 74.84% | 20.96% | 2.48% | 1.72% | 23.85% | 1478.0 |
| rc_non_iid (100kbps) | 15 | 77.42% | 18.57% | 2.21% | 1.80% | 21.16% | 1474.2 |
| 50kbps_extreme (alpha=0.1) | 15 | 72.25% | 21.57% | 2.69% | 3.48% | 25.14% | 1444.1 |
| 250kbps_loose (alpha=0.1) | 15 | 75.44% | 21.67% | 2.34% | 0.55% | 24.14% | 1499.2 |

## 5. Energy-Binding `wisdm` Reliability & On-Air Waste

| Regime | Method | Runs | Abstain % | Lost % | Energy Drop % | Wasted KB | Mean Energy (J) |
|---|---|---:|---:|---:|---:|---:|---:|
| Track A (100kbps) | `heterocomp` | 5 | 2.36% | 0.13% | 0.88% | 0.8 | 2.075 |
| Track A (100kbps) | `stc_capped_gr_02` | 5 | 0.00% | 0.85% | 1.26% | 3.9 | 2.075 |
| Track A (100kbps) | `stc_best_val` | 5 | 0.00% | 1.00% | 2.48% | 5.5 | 2.163 |
| Track A (100kbps) | `topk2_capped_gr_05` | 5 | 0.00% | 1.22% | 2.72% | 7.0 | 2.182 |
| alpha=0.5 (100kbps) | `heterocomp` | 5 | 1.84% | 0.18% | 0.97% | 2.0 | 1.969 |
| alpha=0.5 (100kbps) | `stc_capped_gr_02` | 5 | 0.00% | 0.88% | 1.25% | 6.8 | 1.966 |
| alpha=0.5 (100kbps) | `stc_best_val` | 5 | 0.00% | 1.23% | 3.04% | 13.7 | 2.117 |
| alpha=0.5 (100kbps) | `topk2_capped_gr_05` | 5 | 0.00% | 1.27% | 2.41% | 12.1 | 2.081 |
| alpha=0.1 (100kbps) | `heterocomp` | 5 | 1.67% | 0.17% | 1.02% | 1.7 | 1.970 |
| alpha=0.1 (100kbps) | `stc_capped_gr_02` | 5 | 0.00% | 0.88% | 1.26% | 6.8 | 1.966 |
| alpha=0.1 (100kbps) | `stc_best_val` | 5 | 0.00% | 1.23% | 3.04% | 13.8 | 2.117 |
| alpha=0.1 (100kbps) | `topk2_capped_gr_05` | 5 | 0.00% | 1.28% | 2.41% | 12.1 | 2.082 |
| rc_non_iid (100kbps) | `heterocomp` | 5 | 1.93% | 0.17% | 0.98% | 1.9 | 1.969 |
| rc_non_iid (100kbps) | `stc_capped_gr_02` | 5 | 0.00% | 0.88% | 1.26% | 6.8 | 1.966 |
| rc_non_iid (100kbps) | `stc_best_val` | 5 | 0.00% | 1.23% | 3.04% | 13.7 | 2.117 |
| rc_non_iid (100kbps) | `topk2_capped_gr_05` | 5 | 0.00% | 1.28% | 2.41% | 12.1 | 2.082 |
| 50kbps_extreme (alpha=0.1) | `heterocomp` | 5 | 3.40% | 0.39% | 1.83% | 3.9 | 2.076 |
| 50kbps_extreme (alpha=0.1) | `stc_capped_gr_02` | 5 | 0.00% | 1.88% | 2.33% | 14.6 | 2.071 |
| 50kbps_extreme (alpha=0.1) | `stc_best_val` | 5 | 0.00% | 2.51% | 4.97% | 27.2 | 2.282 |
| 50kbps_extreme (alpha=0.1) | `topk2_capped_gr_05` | 5 | 0.00% | 2.62% | 4.16% | 24.7 | 2.233 |
| 250kbps_loose (alpha=0.1) | `heterocomp` | 5 | 0.69% | 0.03% | 0.36% | 0.4 | 1.889 |
| 250kbps_loose (alpha=0.1) | `stc_capped_gr_02` | 5 | 0.00% | 0.28% | 0.49% | 2.8 | 1.887 |
| 250kbps_loose (alpha=0.1) | `stc_best_val` | 5 | 0.00% | 0.40% | 1.33% | 4.9 | 1.981 |
| 250kbps_loose (alpha=0.1) | `topk2_capped_gr_05` | 5 | 0.00% | 0.43% | 1.10% | 4.9 | 1.957 |

## 6. Paired Component Ablations (`9` Pairs, `track_b alpha=0.1`, Seeds `[13, 29, 47]`)

| Variant | Pairs | `Full - Variant` Test (pp) | Bootstrap 95% CI (pp) | `p` | Full `1b` % [min–max] | Variant `1b` % [min–max] | Full KB | Variant KB | Variant Abstain % |
|---|---:|---:|---|---:|---|---|---:|---:|---:|
| `greedy_mse_lam0` | 9 | -0.70 | [-2.88, +1.58] | 5.77e-01 | 75.2% [58.0–86.8] | 1.0% [0.1–2.2] | 1474.1 | 10525.0 | 0.26% |
| `rd_lam10` | 9 | -1.08 | [-2.95, +0.67] | 3.07e-01 | 75.2% [58.0–86.8] | 18.3% [9.5–32.5] | 1474.1 | 4790.8 | 0.30% |
| `rd_lam32_nodecay` | 9 | +0.73 | [-0.22, +1.87] | 2.39e-01 | 75.2% [58.0–86.8] | 75.0% [59.1–87.0] | 1474.1 | 1475.0 | 0.83% |
| `rd_lam32_noguard` | 9 | -0.05 | [-0.46, +0.31] | 8.28e-01 | 75.2% [58.0–86.8] | 75.4% [58.0–87.4] | 1474.1 | 1475.5 | 0.23% |
| `rd_lam32_noef` | 9 | +1.04 | [-1.01, +3.45] | 4.13e-01 | 75.2% [58.0–86.8] | 2.5% [0.0–7.7] | 1474.1 | 1749.5 | 0.26% |

## 7. Bidirectional `int8_dl` (`9` Pairs, `track_b alpha=0.1`, Seeds `[13, 29, 47]`)

- **INT8-DL vs. FP32-DL Final Test (`heterocomp`):** **-0.01 pp** (`p = 0.9478`)
- **Total `Up+Down` Compression Factor (`FP32-DL / INT8-DL`):** **2.97x–3.03x** (mean **3.00x**)
- **Matched Uplink vs. `stc_best_val_int8dl`:** **6/9** wins, **+2.62 pp** (`p = 0.0436`)
- **Matched `Up+Down` vs. `stc_best_val_int8dl`:** **6/9** wins, **+0.68 pp** (`p = 0.2657`)
