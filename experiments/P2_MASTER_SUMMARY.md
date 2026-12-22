# Protocol v7 P2 Master Summary (`633 / 633` Test Runs)

- **Total Verified Runs:** **633** (`main`: 240, `radios`: 150, `alpha05`: 120, `rc_non_iid`: 60, `ablations`: 45, `int8_dl`: 18)
- **Frozen References:** `experiments/p2_val_anchors.json`, `experiments/p2_centralized_val_ref.json`, `experiments/stc_best_val_frozen.json`

## 1. Grand 90-Cell Cross-Regime Table (`main` + `radios` + `alpha05` + `rc_non_iid` = `570` Runs)

| Baseline Comparator | Cells | Matched-Byte Val Wins | Mean Diff (pp) | Bootstrap 95% CI (pp) | Paired `t` `p` | Final Test Wins | Final Test Diff (pp) | Test `p` |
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

## 2. Monotonic Online Precision Escalation (`heterocomp` Mean Bit-Width Mix)

| Regime | Runs | `1-bit` % | `2-bit` % | `4-bit` % | `No-Update` % | Active Multi-Bit (`2b+4b`) % | Mean Total KB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Track A (100kbps) | 15 | 91.42% | 6.18% | 0.32% | 2.07% | 6.64% | 535.8 |
| alpha=0.5 (100kbps) | 15 | 78.17% | 18.76% | 1.32% | 1.75% | 20.43% | 1450.3 |
| alpha=0.1 (100kbps) | 15 | 74.84% | 20.96% | 2.48% | 1.72% | 23.85% | 1478.0 |
| rc_non_iid (100kbps) | 15 | 77.42% | 18.57% | 2.21% | 1.80% | 21.16% | 1474.2 |
| 50kbps_extreme (alpha=0.1) | 15 | 72.25% | 21.57% | 2.69% | 3.48% | 25.14% | 1444.1 |
| 250kbps_loose (alpha=0.1) | 15 | 75.44% | 21.67% | 2.34% | 0.55% | 24.14% | 1499.2 |

## 3. Energy-Binding `wisdm` Reliability & On-Air Waste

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

## 4. Paired Component Ablations (`9` Pairs, `track_b alpha=0.1`, Seeds `[13, 29, 47]`)

| Variant | Pairs | `Full - Variant` Test (pp) | Bootstrap 95% CI (pp) | `p` | Full `1b` % [min–max] | Variant `1b` % [min–max] | Full KB | Variant KB | Variant Abstain % |
|---|---:|---:|---|---:|---|---|---:|---:|---:|
| `greedy_mse_lam0` | 9 | -0.70 | [-2.88, +1.58] | 5.77e-01 | 75.2% [58.0–86.8] | 1.0% [0.1–2.2] | 1474.1 | 10525.0 | 0.26% |
| `rd_lam10` | 9 | -1.08 | [-2.95, +0.67] | 3.07e-01 | 75.2% [58.0–86.8] | 18.3% [9.5–32.5] | 1474.1 | 4790.8 | 0.30% |
| `rd_lam32_nodecay` | 9 | +0.73 | [-0.22, +1.87] | 2.39e-01 | 75.2% [58.0–86.8] | 75.0% [59.1–87.0] | 1474.1 | 1475.0 | 0.83% |
| `rd_lam32_noguard` | 9 | -0.05 | [-0.46, +0.31] | 8.28e-01 | 75.2% [58.0–86.8] | 75.4% [58.0–87.4] | 1474.1 | 1475.5 | 0.23% |
| `rd_lam32_noef` | 9 | +1.04 | [-1.01, +3.45] | 4.13e-01 | 75.2% [58.0–86.8] | 2.5% [0.0–7.7] | 1474.1 | 1749.5 | 0.26% |

## 5. Bidirectional `int8_dl` (`9` Pairs, `track_b alpha=0.1`, Seeds `[13, 29, 47]`)

- **INT8-DL vs. FP32-DL Final Test (`heterocomp`):** **-0.01 pp** (`p = 0.9478`)
- **Total `Up+Down` Compression Factor (`FP32-DL / INT8-DL`):** **2.97x–3.03x** (mean **3.00x**)
- **Matched Uplink vs. `stc_best_val_int8dl`:** **6/9** wins, **+2.62 pp** (`p = 0.0436`)
- **Matched `Up+Down` vs. `stc_best_val_int8dl`:** **6/9** wins, **+0.68 pp** (`p = 0.2657`)
