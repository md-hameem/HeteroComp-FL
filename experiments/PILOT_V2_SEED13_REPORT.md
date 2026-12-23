> **Historical Archive:** Captures pre-Protocol v7 state; superseded by [docs/PROTOCOL_V7.md](../docs/PROTOCOL_V7.md) and [experiments/P2_MASTER_SUMMARY.md](P2_MASTER_SUMMARY.md) (765/765 runs complete).

# Kaggle Pilot Report v2 — `track_a`, Seed `13` (`500kbps`, Commit `565cabc`)

**Source Artifacts:** `notebooks/archive/pilot_v2_seed13_executed.ipynb` and `experiments/pilot_v2_seed13_summary.csv` (extracted from `heterocomp_artifacts.tar.gz`, executed on Kaggle `2 × Tesla T4`, `4` CPU cores, `31.3 GB` RAM, PyTorch `2.11.0+cu130`).

---

## 1. Improvements Confirmed vs. Pilot v1
- **Controller latency `< 1.0 ms` (`PASS` on all 3 datasets):** `0.815 ms` (`uci_har`), `0.858 ms` (`wisdm`), `0.779 ms` (`edge_iiot`) — down from `2.46–2.59 ms` in Pilot v1.
- **`step0_sanity` isolation fixed:** Zero duplicate `fedavg` rows (`24` clean rows in Cell 6 table; `step0_sanity` properly ran 50 rounds: `uci_har 0.6401`, `wisdm 0.1951`, `edge_iiot 0.5015`).
- **`SCAFFOLD` divergence fixed:** Recovered from `0.1590 / 0.0559 / 0.0015` to `0.7193 / 0.2175 / 0.4875` test scores (though still trailing `FedAvg`, expected under 53.8% deadline misses when control variates skip updates).
- **`adamc` dense-bitmask bug fixed:** Cut uploaded volume by **63%–69%** vs. `FedAvg` (`17.2 MB` vs `47.9 MB` on `uci_har`; `31.6 MB` vs `90.3 MB` on `wisdm`; `11.2 MB` vs `36.3 MB` on `edge_iiot`) with `0.00%` deadline misses.
- **Automatic $\tau_{d,\alpha}$ & right-censoring active:** Computed $\tau_{\text{uci\_har}}=0.7560$, $\tau_{\text{wisdm}}=0.2460$, $\tau_{\text{edge\_iiot}}=0.5065$; flagged `fedprox` and `scaffold` on `uci_har` as `not reached`.

---

## 2. Observed Quantitative Summary (`track_a`, `seed=13`, `500kbps`)

| Dataset ($\tau_{d,\alpha}$) | Method | Test Score | Val EMA | Total (KB) | Bytes to Target | Miss (%) | Ctrl (ms) | Energy (J) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UCI-HAR** (`0.7560`) | **heterocomp** | **0.7929** | **0.8006** | 25,425.0 | 20,899.5 KB | **0.00%** | 0.815 | 2.169 |
| UCI-HAR | qsgd (4-bit) | 0.7816 | 0.7954 | 11,423.2 | **9,406.1 KB** | 12.21% | 2.246 | 1.177 |
| UCI-HAR | fedsparq | 0.7810 | 0.7886 | 32,443.8 | 27,593.8 KB | 36.07% | 0.420 | 1.398 |
| UCI-HAR | fedavg | 0.7793 | 0.7774 | 47,878.6 | 45,954.6 KB | 53.79% | 0.006 | 1.320 |
| UCI-HAR | adamc | 0.7748 | 0.7936 | 17,189.8 | 14,400.2 KB | **0.00%** | 0.539 | 1.820 |
| UCI-HAR | fedprox | 0.7736 | 0.7612 | 47,878.6 | `not reached` | 53.79% | 0.006 | 1.320 |
| UCI-HAR | topk (10%) | 0.7736 | 0.7831 | 11,919.4 | 9,978.2 KB | 12.71% | 0.565 | 1.188 |
| UCI-HAR | scaffold | 0.7193 | 0.6967 | 47,878.6 | `not reached` | 53.79% | 0.006 | 1.320 |
| **WISDM-P** (`0.2460`) | qsgd (4-bit) | **0.2681** | 0.2554 | 21,178.0 | **9,937.1 KB** | 10.67% | 2.338 | 1.176 |
| WISDM-P | topk (10%) | 0.2650 | 0.2503 | 22,084.6 | 12,110.4 KB | 11.25% | 0.603 | 1.185 |
| WISDM-P | adamc | 0.2613 | 0.2674 | 31,574.5 | 17,140.4 KB | **0.00%** | 0.656 | 1.834 |
| WISDM-P | **heterocomp** | 0.2494 | **0.2735** | 46,862.8 | 22,221.6 KB | **0.00%** | 0.858 | 2.181 |
| WISDM-P | fedsparq | 0.2403 | 0.2431 | 59,631.7 | 42,075.4 KB | 32.63% | 0.484 | 1.467 |
| WISDM-P | fedprox | 0.2338 | 0.2497 | 90,312.4 | 62,701.3 KB | 52.17% | 0.006 | 1.394 |
| WISDM-P | fedavg | 0.2216 | 0.2489 | 90,312.4 | 58,924.8 KB | 52.17% | 0.006 | 1.394 |
| WISDM-P | scaffold | 0.2175 | 0.2513 | 90,312.4 | 63,094.7 KB | 52.17% | 0.006 | 1.394 |
| **Edge-IIoTset** (`0.5065`) | qsgd (4-bit) | **0.5680** | 0.5259 | 7,444.1 | **2,776.9 KB** | 11.80% | 2.056 | 0.892 |
| Edge-IIoTset | **heterocomp** | 0.5654 | **0.5286** | 16,649.2 | 6,177.0 KB | **0.00%** | 0.779 | 2.276 |
| Edge-IIoTset | adamc | 0.5594 | 0.5225 | 11,180.8 | 4,162.5 KB | **0.00%** | 0.542 | 1.835 |
| Edge-IIoTset | fedavg | 0.5533 | 0.5258 | 36,326.0 | 12,624.1 KB | 45.90% | 0.005 | 1.470 |
| Edge-IIoTset | topk (10%) | 0.5507 | 0.5230 | 7,775.8 | 2,887.3 KB | 12.20% | 0.543 | 0.922 |
| Edge-IIoTset | fedprox | 0.5499 | 0.5252 | 36,326.0 | 12,624.1 KB | 45.90% | 0.005 | 1.470 |
| Edge-IIoTset | fedsparq | 0.5457 | 0.5249 | 19,019.9 | 9,260.9 KB | 26.10% | 0.397 | 1.290 |
| Edge-IIoTset | scaffold | 0.4875 | 0.4989 | 36,326.0 | 34,043.4 KB | 45.90% | 0.005 | 1.470 |

---

## 3. Root-Cause Diagnosis for Next Step (`Step C`)
1. **Why `heterocomp` still picked `8-bit` in ~98% of rounds (`uci_har`: `1370/1400`, `wisdm`: `2362/2400`, `edge_iiot`: `978/1000`):**
   - Verified directly on a `CNN1DTwoBlock` gradient: current mid-riser symmetric quantization `(2^b - 1)` lacks an exact `0.0` level, so near-zero entries round to $\pm A/(2^b - 1)$, yielding `mse/||r||^2 = 10.131` at `2-bit` and `0.369` at `4-bit` (`contraction = 0.631 < 0.90`).
   - Switching to **zero-centered quantization** (`half_levels = 2^(b-1) - 1`, exact `0.0` level) drops `2-bit` MSE by `16.5×` (`0.613`) and `4-bit` MSE by `2.8×` (`0.130`, contraction `0.870`), allowing `sufficient_contraction_delta = 0.85` to pick `4-bit` / `2-bit` cleanly and cut bytes by ~2× to beat `QSGD` & `adamc` on `bytes_to_target`.
2. **`QSGD` `ctrl_ms = 2.06–2.34 ms`:** `qsgd` still uses `torch.quantile` in `uniform_quantize_sparse` (`2.2 ms`), whereas `heterocomp` dropped to `0.78–0.86 ms`.
3. **`WISDM-P` low accuracy (`0.249–0.268`):** Under-converged after 200 rounds at `lr=0.05` on raw 20 Hz 18-class windows without `GroupNorm` / LR tuning.
4. **Baselines not yet byte-matched ($\pm 2\%$):** `qsgd` (`11.4 MB`), `topk` (`11.9 MB`), `adamc` (`17.2 MB`), `heterocomp` (`25.4 MB`), and `fedsparq` (`32.4 MB`) all transmit at different byte budgets right now.
