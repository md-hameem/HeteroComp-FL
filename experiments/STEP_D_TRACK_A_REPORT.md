> **Historical Archive:** Captures pre-Protocol v7 state; superseded by [docs/PROTOCOL_V7.md](../docs/PROTOCOL_V7.md) and [experiments/P2_MASTER_SUMMARY.md](P2_MASTER_SUMMARY.md) (765/765 runs complete).

# Step D Track A 5-Seed & Ablation Report (`500kbps` & `100kbps`, Commit `b9c8de2`)

**Source Artifacts:** [`notebooks/archive/step_d_track_a_executed.ipynb`](../notebooks/archive/step_d_track_a_executed.ipynb), [`experiments/step_d_track_a_summary.csv`](step_d_track_a_summary.csv) (`330` main runs across `5` seeds × `11` methods × `3` datasets × `2` radios), and [`experiments/step_d_track_a_ablations.csv`](step_d_track_a_ablations.csv) (`120` ablation runs across `5` seeds × `4` ablation configs × `3` datasets × `2` radios).

Executed cleanly on Kaggle `2 × Tesla T4` (`4` CPU cores, `31.3 GB` RAM, PyTorch `2.11.0+cu130`), passing `22/22` unit/contract tests (`pytest -q`).

---

## 1. Key Findings Summary (5-Seed Statistical Rigor)

1. **Consistent Near-Zero Deadline Misses & `3×–6×` Byte Savings vs. Core Literature Baselines:**
   - Across `30` `heterocomp` main runs (`5` seeds × `3` datasets × `2` radios), `heterocomp` achieved **`0.04%–0.31%` mean deadline misses** and **`0.00%–0.40%` contraction-guard triggers**, while core baselines suffered **`10.7%–25.5%`** (`topk`/`qsgd`), **`25.2%–50.1%`** (`fedsparq`), and **`47.3%–76.2%`** (`fedavg`/`fedprox`/`scaffold`) misses.
   - `heterocomp` reached target $\tau_{d}$ in **`4/5` (`uci_har 500kbps`)** and **`5/5`** across the remaining 5 `(dataset, radio)` settings, reducing **total uploaded KB by `66.10%–86.00%` vs. `fedavg`** and **censored `bytes_to_target` by `82.92%–93.15%`** (`15%–35%` fewer total bytes than `qsgd`/`topk`). *(Note: This pre-Step-D2 sweep was archived after forensic audit revealed a `topk4_ef` `0.10`-ratio/budget-clamp bug and `WISDM-P`/`Edge-IIoTset` data issues, both fixed in Step D2.)*
2. **CRITICAL `G001` Falsification Discovery (`topk4_ef` vs. `heterocomp`):**
   - Our newly implemented falsification baseline **`topk4_ef` (`Top-k` `ratio=0.25` + fixed `4-bit` + `EF`)** outperformed `heterocomp` on **all `6/6` `(dataset, radio)` regimes in total uploaded bytes** (`2.88–9.81 MB` vs. `4.84–19.63 MB`, **`-41% to -50%` smaller!**) and achieved **higher mean test accuracy on `5/6` regimes** (`0.8496 vs. 0.8332` on `uci_har 500k`; `0.8551 vs. 0.8430` on `uci_har 100k`; `0.5514 vs. 0.5420` on `edge_iiot 500k`; `0.5543 vs. 0.5375` on `edge_iiot 100k`; `0.2493 vs. 0.2341` on `wisdm 100k`) with **`0.00%` deadline misses**.
   - **Root Mathematical Cause:** Setting `sufficient_contraction_delta = 0.85` requires `rel_mse <= 0.15`. At `25%` sparsity + `4-bit` quantization, `rel_mse` sits right around **`0.16–0.22`** (`> 0.15`), causing `heterocomp` to reject `(0.25d, 4-bit)` (`2.0 * d` bits) and select `(0.25d, 8-bit)` (`3.0 * d` bits) in **`72%–94%` of client rounds**—doubling wire bits without improving accuracy when EF handles `~18%` quantization error cleanly.
3. **CRITICAL Ablation Discovery (`no_ef`, `greedy_mse`, `no_staleness_decay`, `snr_threshold`):**
   - **`greedy_mse` (`sufficient_contraction_delta: null`):** Proves our sufficient-contraction guard cuts **`64%–71%` of uploaded bytes** (`9.7 MB vs. 29.6 MB` on `uci_har`, `19.6 MB vs. 54.9 MB` on `wisdm`, `4.95 MB vs. 16.77 MB` on `edge_iiot`) at matching accuracy (`0.833 vs. 0.838`)!
   - **`no_ef`:** Lower Val EMA on all `6/6` settings (`-0.2 pp to -1.6 pp`), yet uploaded `40%–45%` fewer bytes than `full_heterocomp` because without accumulated residual tails (`r = g`), `delta_suff = 0.85` accepted `4-bit` `37%–39%` of the time instead of `18%–21%`.
   - **`no_staleness_decay` & `snr_threshold`:** Near-identical on `Track A` (expected because `no_update` dropout rate was `< 0.5%`; `staleness_decay` requires forced 10%/30% dropout stress).

---

## 2. Full 5-Seed Quantitative Tables (`Track A`, `seeds = [13, 29, 47, 71, 101]`)

### 2.1 `500kbps` LTE-M Regime (`165` Runs)

| Dataset ($\tau_{d}$) | Method | Test Mean ± SD | Test Med [IQR] | Val EMA | Total KB | `bytes_to_τ` Med [IQR] | Miss (%) | Bit `(2/4/8 %)` | Ctrl (ms) | Energy (J) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UCI-HAR** (`0.8340`) | **heterocomp** | 0.8332 ± 0.0383 | 0.8119 [0.0319] | 0.8731 | 9,718.7 | 2,612.1 [668.0] (`4/5`) | 0.07 | 3.2/18.5/78.3 | 1.238 | 1.319 |
| UCI-HAR | **topk4_ef** (`G001`) | **0.8496 ± 0.0352** | **0.8427** [0.0061] | 0.8744 | **5,280.1** | **2,005.7** [393.0] (`4/5`) | **0.00** | 0/100/0 | 0.895 | 1.079 |
| UCI-HAR | qsgd | 0.8461 ± 0.0307 | 0.8342 [0.0021] | 0.8770 | 13,301.5 | 3,591.0 [370.1] (`4/5`) | 13.21 | 0/86.8/0 | 0.672 | 1.169 |
| UCI-HAR | topk | 0.8397 ± 0.0263 | 0.8241 [0.0366] | 0.8679 | 13,848.0 | 4,786.4 [1195.2] (`4/5`) | 13.93 | — | 0.602 | 1.177 |
| UCI-HAR | adamc | 0.8421 ± 0.0378 | 0.8245 [0.0343] | 0.8689 | 20,055.0 | 5,945.0 [1178.3] (`4/5`) | **0.00** | — | 0.778 | 1.786 |
| UCI-HAR | fedadaptq | 0.8295 ± 0.0480 | 0.8132 [0.0542] | **0.8775** | 24,975.2 | 6,241.2 [1357.0] (`4/5`) | 13.21 | 0/10.2/76.6 | 0.623 | 1.529 |
| UCI-HAR | fedsparq | 0.8477 ± 0.0388 | 0.8406 [0.0455] | 0.8720 | 33,616.2 | 12,448.2 [973.2] (`4/5`) | 33.53 | — | 0.484 | 1.344 |
| UCI-HAR | fl_cate | 0.8419 ± 0.0495 | 0.8406 [0.0464] | 0.8706 | 40,142.6 | 16,443.8 [3921.9] (`4/5`) | 39.87 | — | 0.484 | 1.339 |
| UCI-HAR | scaffold | 0.8456 ± 0.0350 | 0.8394 [0.0280] | 0.8725 | 53,974.5 | 25,165.3 [5300.9] (`4/5`) | 55.80 | — | 0.007 | 1.269 |
| UCI-HAR | fedprox | 0.8095 ± 0.0597 | 0.8376 [0.0332] | 0.8516 | 53,974.5 | 29,438.0 [3682.8] (`4/5`) | 55.80 | — | 0.007 | 1.269 |
| UCI-HAR | fedavg | 0.7940 ± 0.0275 | 0.7985 [0.0179] | 0.8415 | 53,974.5 | 22,330.7 [3488.2] (`4/5`) | 55.80 | — | 0.006 | 1.269 |
| **WISDM-P** (`0.2090`) | **heterocomp** | 0.2353 ± 0.0246 | 0.2353 [0.0217] | 0.2738 | 19,627.0 | 2,328.0 [2901.5] (`5/5`) | 0.04 | 3.8/3.0/93.2 | 1.358 | 1.423 |
| WISDM-P | topk4_ef | 0.2260 ± 0.0372 | 0.2423 [0.0338] | 0.2716 | **9,809.6** | **1,032.2** [504.9] (`5/5`) | **0.00** | 0/100/0 | 0.894 | 1.130 |
| WISDM-P | qsgd | 0.2383 ± 0.0264 | 0.2459 [0.0175] | 0.2676 | 24,721.9 | 4,948.1 [4411.1] (`5/5`) | 13.62 | 0/86.4/0 | 0.694 | 1.214 |
| WISDM-P | topk | 0.2336 ± 0.0238 | 0.2456 [0.0264] | 0.2630 | 25,771.4 | 4,657.1 [4580.6] (`5/5`) | 14.22 | — | 0.653 | 1.217 |
| WISDM-P | adamc | 0.2544 ± 0.0437 | 0.2431 [0.0298] | 0.2724 | 37,292.4 | 4,600.6 [5264.0] (`5/5`) | **0.00** | — | 0.753 | 1.893 |
| WISDM-P | fedadaptq | 0.2439 ± 0.0441 | 0.2353 [0.0665] | 0.2689 | 46,387.3 | 6,103.7 [3877.5] (`5/5`) | 13.62 | 0/10.3/76.1 | 0.612 | 1.583 |
| WISDM-P | fedsparq | 0.2481 ± 0.0253 | 0.2574 [0.0395] | 0.2507 | 63,028.8 | 21,806.2 [18902.7] (`5/5`) | 34.89 | — | 0.503 | 1.374 |
| WISDM-P | fl_cate | 0.2338 ± 0.0395 | 0.2238 [0.0107] | 0.2526 | 72,735.3 | 32,343.6 [19453.3] (`5/5`) | 40.75 | — | 0.508 | 1.378 |
| WISDM-P | scaffold | **0.2553 ± 0.0188** | **0.2601** [0.0295] | **0.2970** | 96,904.2 | 10,548.6 [3419.8] (`5/5`) | 57.52 | — | 0.006 | 1.286 |
| WISDM-P | fedprox | 0.2121 ± 0.0412 | 0.2046 [0.0744] | 0.2184 | 96,904.2 | 17,679.1 [41154.1] (`5/5`) | 57.52 | — | 0.006 | 1.286 |
| WISDM-P | fedavg | 0.1996 ± 0.0547 | 0.1815 [0.0594] | 0.2126 | 96,904.2 | 31,171.1 [48658.1] (`5/5`) | 57.52 | — | 0.006 | 1.286 |
| **Edge-IIoT** (`0.5088`) | **heterocomp** | 0.5420 ± 0.0110 | 0.5452 [0.0155] | 0.5336 | 4,953.4 | 1,844.9 [452.5] (`5/5`) | 0.04 | 2.9/3.2/93.9 | 1.046 | 0.763 |
| Edge-IIoT | topk4_ef | 0.5514 ± 0.0201 | 0.5446 [0.0130] | 0.5348 | **2,921.8** | **1,012.0** [213.0] (`5/5`) | **0.00** | 0/100/0 | 0.697 | 0.608 |
| Edge-IIoT | qsgd | 0.5472 ± 0.0158 | 0.5445 [0.0236] | 0.5345 | 7,539.7 | 2,776.9 [1334.1] (`5/5`) | 10.66 | 0/89.3/0 | 0.582 | 0.670 |
| Edge-IIoT | topk | 0.5488 ± 0.0239 | 0.5507 [0.0197] | 0.5334 | 7,872.6 | 2,887.3 [647.1] (`5/5`) | 11.10 | — | 0.504 | 0.677 |
| Edge-IIoT | adamc | 0.5498 ± 0.0242 | 0.5413 [0.0248] | 0.5341 | 11,253.3 | 3,636.2 [745.2] (`5/5`) | **0.00** | — | 0.559 | 1.207 |
| Edge-IIoT | fedadaptq | 0.5462 ± 0.0139 | 0.5448 [0.0141] | 0.5340 | 14,317.2 | 5,241.1 [959.6] (`5/5`) | 10.66 | 0/8.5/80.9 | 0.582 | 0.974 |
| Edge-IIoT | fedsparq | **0.5545 ± 0.0248** | 0.5457 [0.0200] | 0.5332 | 18,702.5 | 7,796.6 [2304.2] (`5/5`) | 25.24 | — | 0.411 | 0.871 |
| Edge-IIoT | fl_cate | 0.5539 ± 0.0245 | **0.5556** [0.0288] | **0.5349** | 22,875.3 | 10,355.5 [3074.8] (`5/5`) | 30.58 | — | 0.486 | 0.906 |
| Edge-IIoT | fedavg | 0.5468 ± 0.0338 | 0.5533 [0.0293] | 0.5296 | 35,387.2 | 17,323.8 [7990.4] (`5/5`) | 47.30 | — | 0.005 | 0.921 |
| Edge-IIoT | fedprox | 0.5454 ± 0.0334 | 0.5499 [0.0248] | 0.5292 | 35,387.2 | 15,243.6 [6243.8] (`5/5`) | 47.30 | — | 0.005 | 0.921 |
| Edge-IIoT | scaffold | 0.5133 ± 0.0177 | 0.5180 [0.0117] | 0.5135 | 35,387.2 | 17,962.3 [4667.2] (`2/5`) | 47.30 | — | 0.005 | 0.921 |

### 2.2 `100kbps` NB-IoT Regime (`165` Runs)

| Dataset ($\tau_{d}$) | Method | Test Mean ± SD | Test Med [IQR] | Val EMA | Total KB | `bytes_to_τ` Med [IQR] | Miss (%) | Bit `(2/4/8 %)` | Ctrl (ms) | Energy (J) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UCI-HAR** (`0.8070`) | **heterocomp** | 0.8430 ± 0.0418 | 0.8354 [0.0143] | **0.8798** | 9,111.0 | 2,490.3 [1034.5] (`5/5`) | 0.31 | 6.7/21.1/71.9 | 1.251 | 3.035 |
| UCI-HAR | **topk4_ef** | **0.8551 ± 0.0307** | **0.8532** [0.0264] | 0.8788 | **5,136.9** | **1,407.6** [214.8] (`5/5`) | **0.00** | 0/100/0 | 0.855 | 2.390 |
| UCI-HAR | qsgd | 0.8496 ± 0.0376 | 0.8412 [0.0105] | 0.8745 | 11,608.8 | 3,111.6 [449.3] (`5/5`) | 24.31 | 0/75.7/0 | 0.650 | 2.078 |
| UCI-HAR | topk | 0.8441 ± 0.0330 | 0.8358 [0.0277] | 0.8790 | 12,079.9 | 3,646.1 [184.3] (`5/5`) | 24.97 | — | 0.616 | 2.093 |
| UCI-HAR | adamc | 0.8468 ± 0.0380 | 0.8360 [0.0106] | 0.8745 | 18,238.1 | 5,179.8 [2031.9] (`5/5`) | **0.00** | — | 0.691 | 4.281 |
| UCI-HAR | fedadaptq | 0.8532 ± 0.0290 | 0.8512 [0.0204] | 0.8772 | 20,976.0 | 6,064.1 [1322.2] (`5/5`) | 24.31 | 0/14.2/61.4 | 0.600 | 2.827 |
| UCI-HAR | fedsparq | 0.8359 ± 0.0361 | 0.8400 [0.0392] | 0.8584 | 24,082.9 | 10,206.9 [1683.5] (`4/5`) | 50.09 | — | 0.516 | 2.024 |
| UCI-HAR | fl_cate | 0.8257 ± 0.0309 | 0.8372 [0.0089] | 0.8677 | 27,094.4 | 13,038.0 [3338.0] (`4/5`) | 57.41 | — | 0.506 | 1.925 |
| UCI-HAR | scaffold | 0.8192 ± 0.0455 | 0.8155 [0.0098] | 0.8400 | 31,759.9 | 20,384.8 [4783.7] (`4/5`) | 74.01 | — | 0.007 | 1.469 |
| UCI-HAR | fedavg | 0.7989 ± 0.0140 | 0.7976 [0.0170] | 0.8219 | 31,759.9 | 20,953.6 [1876.8] (`4/5`) | 74.01 | — | 0.007 | 1.469 |
| UCI-HAR | fedprox | 0.7835 ± 0.0487 | 0.7781 [0.0109] | 0.8134 | 31,759.9 | 20,605.3 [3888.2] (`3/5`) | 74.01 | — | 0.007 | 1.469 |
| **WISDM-P** (`0.1410`) | **heterocomp** | 0.2341 ± 0.0331 | 0.2351 [0.0317] | 0.2627 | 18,460.2 | 677.4 [535.8] (`5/5`) | 0.04 | 7.5/5.7/86.8 | 1.395 | 3.330 |
| WISDM-P | topk4_ef | **0.2493 ± 0.0314** | **0.2514** [0.0210] | 0.2646 | **9,537.8** | **275.4** [183.3] (`5/5`) | **0.00** | 0/100/0 | 0.872 | 2.539 |
| WISDM-P | qsgd | 0.2459 ± 0.0350 | 0.2439 [0.0371] | 0.2572 | 21,579.0 | 1,014.0 [739.3] (`5/5`) | 24.65 | 0/75.4/0 | 0.655 | 2.162 |
| WISDM-P | topk | 0.2359 ± 0.0293 | 0.2297 [0.0527] | 0.2586 | 22,394.3 | 1,252.5 [500.8] (`5/5`) | 25.51 | — | 0.636 | 2.186 |
| WISDM-P | adamc | 0.2375 ± 0.0236 | 0.2399 [0.0191] | **0.2653** | 33,859.5 | 990.5 [481.4] (`5/5`) | **0.00** | — | 0.725 | 4.555 |
| WISDM-P | fedadaptq | 0.2365 ± 0.0298 | **0.2514** [0.0482] | 0.2652 | 38,739.9 | 1,630.5 [784.9] (`5/5`) | 24.65 | 0/15.1/60.3 | 0.587 | 2.947 |
| WISDM-P | fedsparq | 0.1991 ± 0.0655 | 0.1897 [0.0291] | 0.2126 | 41,973.3 | 3,185.6 [874.5] (`5/5`) | 50.09 | — | 0.518 | 2.069 |
| WISDM-P | fl_cate | 0.2110 ± 0.0341 | 0.2076 [0.0612] | 0.2128 | 45,850.9 | 3,879.7 [399.0] (`5/5`) | 56.21 | — | 0.516 | 1.975 |
| WISDM-P | scaffold | 0.2289 ± 0.0297 | 0.2409 [0.0108] | 0.2602 | 54,452.0 | 2,186.8 [380.9] (`5/5`) | 76.15 | — | 0.007 | 1.466 |
| WISDM-P | fedavg | 0.1438 ± 0.0292 | 0.1489 [0.0223] | 0.1488 | 54,452.0 | 9,892.7 [9226.5] (`5/5`) | 76.15 | — | 0.006 | 1.466 |
| WISDM-P | fedprox | 0.1385 ± 0.0296 | 0.1235 [0.0308] | 0.1583 | 54,452.0 | 8,753.5 [2281.2] (`5/5`) | 76.15 | — | 0.007 | 1.466 |
| **Edge-IIoT** (`0.5050`) | **heterocomp** | 0.5375 ± 0.0120 | 0.5339 [0.0101] | 0.5348 | 4,843.2 | 1,434.5 [176.3] (`5/5`) | 0.08 | 4.9/4.0/91.0 | **0.987** | 2.220 |
| Edge-IIoT | topk4_ef | 0.5543 ± 0.0222 | 0.5446 [0.0240] | 0.5356 | **2,879.0** | **663.9** [242.3] (`5/5`) | **0.00** | 0/100/0 | 0.592 | 1.734 |
| Edge-IIoT | qsgd | 0.5492 ± 0.0143 | 0.5476 [0.0183] | **0.5359** | 7,018.1 | 1,570.5 [489.7] (`5/5`) | 16.88 | 0/83.1/0 | 0.569 | 1.629 |
| Edge-IIoT | topk | 0.5486 ± 0.0257 | 0.5415 [0.0174] | 0.5327 | 7,323.4 | 2,383.2 [416.3] (`5/5`) | 17.34 | — | 0.492 | 1.669 |
| Edge-IIoT | adamc | 0.5495 ± 0.0220 | 0.5413 [0.0233] | 0.5354 | 10,688.2 | 3,155.7 [452.1] (`5/5`) | **0.00** | — | 0.496 | 3.510 |
| Edge-IIoT | fedadaptq | 0.5477 ± 0.0137 | 0.5495 [0.0085] | 0.5336 | 13,014.4 | 3,324.1 [530.6] (`5/5`) | 16.88 | 0/11.6/71.5 | 0.491 | 2.400 |
| Edge-IIoT | fedsparq | 0.5504 ± 0.0247 | 0.5488 [0.0210] | 0.5338 | 15,527.7 | 5,374.5 [1027.8] (`5/5`) | 36.40 | — | 0.394 | 1.770 |
| Edge-IIoT | fl_cate | **0.5544 ± 0.0246** | **0.5537** [0.0177] | 0.5357 | 18,365.1 | 5,187.8 [2753.3] (`5/5`) | 43.10 | — | 0.386 | 1.697 |
| Edge-IIoT | fedavg | 0.5461 ± 0.0223 | 0.5383 [0.0175] | 0.5251 | 25,570.0 | 8,397.0 [1747.8] (`5/5`) | 61.94 | — | 0.006 | 1.362 |
| Edge-IIoT | fedprox | 0.5453 ± 0.0231 | 0.5391 [0.0176] | 0.5245 | 25,570.0 | 8,397.0 [1140.7] (`5/5`) | 61.94 | — | 0.006 | 1.362 |
| Edge-IIoT | scaffold | 0.5280 ± 0.0119 | 0.5291 [0.0090] | 0.5168 | 25,570.0 | 18,914.0 [7789.4] (`4/5`) | 61.94 | — | 0.006 | 1.362 |

---

## 3. 5-Seed Spec v3.0 Ablation Study (`120` Ablation Runs vs. `30` Full Runs)

Evaluated against identical main `FedAvg` target thresholds $\tau_{d}$:

| Regime | Variant | Test Mean ± SD | Val EMA | Total KB | `bytes_to_τ` Med | Miss (%) | Bit `(2/4/8 %)` | Ctrl (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `uci_har @ 500k` | **full_heterocomp** | 0.8332 ± 0.0383 | 0.8731 | 9,718.7 | 2,612.1 KB (`4/5`) | 0.07 | 3.2/18.5/78.3 | 1.238 |
| `uci_har @ 500k` | `greedy_mse` | 0.8380 ± 0.0417 | 0.8736 | 29,561.3 | 7,598.2 KB (`4/5`) | 0.01 | 0.0/1.8/98.2 | 0.738 |
| `uci_har @ 500k` | `no_ef` | 0.8372 ± 0.0388 | 0.8689 | 5,568.8 | 1,975.3 KB (`4/5`) | 0.01 | 3.3/37.3/59.4 | 0.875 |
| `uci_har @ 500k` | `no_staleness_decay` | 0.8379 ± 0.0437 | 0.8719 | 9,644.6 | 2,750.7 KB (`4/5`) | 0.07 | 3.2/18.6/78.1 | 1.172 |
| `uci_har @ 500k` | `snr_threshold` | 0.8427 ± 0.0381 | 0.8756 | 9,659.2 | 2,644.3 KB (`4/5`) | 0.10 | 3.2/17.2/79.5 | 1.185 |
| `wisdm @ 500k` | **full_heterocomp** | 0.2353 ± 0.0246 | **0.2738** | 19,627.0 | 2,328.0 KB (`5/5`) | 0.04 | 3.8/3.0/93.2 | 1.358 |
| `wisdm @ 500k` | `greedy_mse` | 0.2356 ± 0.0221 | 0.2718 | 54,941.5 | 6,275.1 KB (`5/5`) | 0.00 | 0.0/0.8/99.2 | 0.770 |
| `wisdm @ 500k` | `no_ef` | 0.2333 ± 0.0287 | 0.2575 | 11,970.2 | 2,102.4 KB (`5/5`) | 0.01 | 3.8/12.6/83.6 | 0.969 |
| `edge_iiot @ 500k` | **full_heterocomp** | 0.5420 ± 0.0110 | 0.5336 | 4,953.4 | 1,844.9 KB (`5/5`) | 0.04 | 2.9/3.2/93.9 | 1.046 |
| `edge_iiot @ 500k` | `greedy_mse` | 0.5453 ± 0.0158 | 0.5351 | 16,773.3 | 5,422.0 KB (`5/5`) | 0.00 | 0.0/1.6/98.4 | 0.620 |
| `edge_iiot @ 500k` | `no_ef` | 0.5459 ± 0.0233 | 0.5312 | 2,708.0 | 1,086.5 KB (`5/5`) | 0.00 | 2.9/7.5/89.6 | 0.727 |
| `uci_har @ 100k` | **full_heterocomp** | 0.8430 ± 0.0418 | **0.8798** | 9,111.0 | 2,490.3 KB (`5/5`) | 0.31 | 6.7/21.1/71.9 | 1.251 |
| `uci_har @ 100k` | `greedy_mse` | 0.8359 ± 0.0437 | 0.8779 | 25,952.0 | 6,077.8 KB (`5/5`) | 0.01 | 0.0/4.7/95.3 | 0.804 |
| `uci_har @ 100k` | `no_ef` | 0.8441 ± 0.0314 | 0.8703 | 5,467.8 | 1,845.1 KB (`5/5`) | 0.01 | 7.0/39.4/53.5 | 0.864 |
| `wisdm @ 100k` | **full_heterocomp** | 0.2341 ± 0.0331 | 0.2627 | 18,460.2 | 677.4 KB (`5/5`) | 0.04 | 7.5/5.7/86.8 | 1.395 |
| `wisdm @ 100k` | `greedy_mse` | 0.2325 ± 0.0416 | 0.2718 | 48,059.6 | 1,881.1 KB (`5/5`) | 0.00 | 0.0/2.6/97.4 | 0.810 |
| `wisdm @ 100k` | `no_ef` | 0.2285 ± 0.0096 | 0.2600 | 11,285.3 | 496.1 KB (`5/5`) | 0.00 | 7.5/13.1/79.4 | 0.936 |
| `edge_iiot @ 100k` | **full_heterocomp** | 0.5375 ± 0.0120 | 0.5348 | 4,843.2 | 1,434.5 KB (`5/5`) | 0.08 | 4.9/4.0/91.0 | **0.987** |
| `edge_iiot @ 100k` | `greedy_mse` | 0.5450 ± 0.0144 | 0.5354 | 15,591.1 | 2,971.0 KB (`5/5`) | 0.00 | 0.0/3.2/96.8 | 0.631 |
| `edge_iiot @ 100k` | `no_ef` | 0.5448 ± 0.0240 | 0.5304 | 2,698.6 | 843.9 KB (`5/5`) | 0.02 | 5.0/7.1/87.9 | 0.711 |

---

## 4. Scientific Action Plan Before `Track B` & Publication (`Step D2`)

1. **Tune `sufficient_contraction_delta` (`0.85 → 0.76–0.78`) to Beat `topk4_ef` (`G001`):**
   - Lowering `sufficient_contraction_delta` slightly from `0.85` (requiring `rel_mse <= 0.15`) to **`0.78`** (`rel_mse <= 0.22`) unlocks `(0.25d, 4-bit)` and `(0.10d, 4-bit)` selections (which currently sit at `0.16–0.21` `rel_mse`), cutting `heterocomp` volume by `~45%–55%` to match/beat `topk4_ef` while preserving `8-bit`/`2-bit` dynamic adaptability in extreme tight/non-IID regimes.
2. **Test Under True Extreme Regimes (`Track B α = 0.1, 0.5` + Tight `b_max` / Forced Dropout):**
   - On `Track A`, `no_ef` (`-0.2 to -1.6 pp` EMA) & `no_staleness_decay` (`< 0.5%` dropouts) were only lightly stressed. Evaluating `Track B` (`N=100, K=20, α=0.1`) and forced dropout stress will differentiate `EF`, `staleness_decay = 0.9`, and adaptive `{2, 4, 8}`-bit against fixed `topk4_ef`.
3. **Note on `controller` Latency:** `greedy_mse` ran in **`0.62–0.81 ms`** (`< 1.0 ms` PASS on all 6 regimes!) even on dual-shard Kaggle because it only evaluates dense/max-k without sparse Stage 1; trimming `(0.05)` or simplifying Stage 1 will push `full_heterocomp` strictly `< 1.0 ms` on Kaggle as well.
