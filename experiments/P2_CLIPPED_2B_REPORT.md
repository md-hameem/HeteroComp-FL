# Protocol v7 Audit Control: Fixed `heterocomp_clipped_2b` (`9` Runs)

- Compares canonical unclipped Dual-Init `2-bit` (`heterocomp`, `M = max(|v|)`) minus fixed full-vector `99.9%`-clipped `heterocomp_clipped_2b` across `uci_har`, `wisdm`, `edge_iiot` x seeds `[13, 29, 47]` (`100kbps_tight`, `track_b alpha=0.1`).
- **Key Finding (Proposition 1 Confirmed Empirically):** Clipping `sp_2b` at the full-vector `99.9%` quantile destroys heavy-tailed spike representation, triggering a **`7.21x` collapse in `sp_2b` selection (`20.66% -> 2.87%`)** and a **`4.42x` spillover into `sp_4b` (`2.50% -> 11.04%`)**.
- **Note on `transmitted_total_bytes`:** `heterocomp_clipped_2b` logs `transmitted_total_bytes` directly; archived `main` `heterocomp` rows predate that field, so matched-byte Val uses `sim_cum_bytes` while `clip_tx_total_bytes` is reported per seed.

## 1. Pooled 9-Pair Summary (`unclipped - clipped_2b`)

- **Final Val EMA:** **`+0.53` pp** (`p = 0.0432`, boot 95% CI `[+0.16, +0.97]` pp)
- **Matched-Byte Val EMA (`sim_cum_bytes`):** **`7/9` wins**, **`+1.06` pp** (`p = 0.0872`, boot 95% CI `[+0.06, +2.04]` pp)
- **Final Test:** **`+0.08` pp** (`p = 0.8233`, boot 95% CI `[-0.40, +0.84]` pp)
- **`arm_sp_2b_pct`:** **`20.66% -> 2.87%`** (`7.21x` collapse)
- **`arm_sp_4b_pct`:** **`2.50% -> 11.04%`** (`4.42x` spillover)

## 2. Per-Dataset Means (`3` Seeds Each)

| Dataset | `1b` (U -> C) | `2b` (U -> C) | `4b` (U -> C) | `ΔVal EMA` (pp) | `ΔMB Val` (pp) | `ΔTest` (pp) | Unclip KB | Clip KB | Clip TX KB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `uci_har` | 84.5% -> 88.9% | 11.8% -> 1.6% | 2.1% -> 8.0% | -0.08 | -0.39 | -0.49 | 1810.6 | 1815.3 | 2009.3 |
| `wisdm` | 78.9% -> 85.6% | 16.8% -> 2.5% | 1.7% -> 9.3% | +0.44 | +1.43 | -0.15 | 1118.1 | 1124.1 | 1314.3 |
| `edge_iiot` | 62.2% -> 78.9% | 33.4% -> 4.4% | 3.7% -> 15.9% | +1.23 | +2.14 | +0.89 | 1493.5 | 1497.2 | 1687.9 |

## 3. Per-Seed Paired Breakdown (`9` Pairs)

| Dataset | Seed | `sp_2b` (U -> C) | `sp_4b` (U -> C) | `ΔVal` (pp) | `ΔMB Val` (pp) | `ΔTest` (pp) | Unclip KB | Clip KB | Clip TX B |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `uci_har` | 13 | 11.5% -> 1.6% | 2.4% -> 8.4% | -0.02 | -0.05 | -0.68 | 1799.5 | 1797.4 | 2037117 |
| `uci_har` | 29 | 14.3% -> 1.8% | 2.0% -> 7.8% | -0.22 | +0.65 | -0.28 | 1826.4 | 1818.5 | 2061459 |
| `uci_har` | 47 | 9.7% -> 1.5% | 1.7% -> 7.8% | +0.02 | -1.79 | -0.51 | 1805.9 | 1829.8 | 2073947 |
| `wisdm` | 13 | 19.6% -> 2.4% | 2.8% -> 13.2% | +0.33 | +0.66 | +0.18 | 1136.8 | 1157.7 | 1380850 |
| `wisdm` | 29 | 14.9% -> 2.1% | 1.1% -> 7.0% | +0.31 | +0.84 | -0.35 | 1103.3 | 1100.6 | 1320463 |
| `wisdm` | 47 | 15.8% -> 3.2% | 1.2% -> 7.6% | +0.68 | +2.78 | -0.29 | 1114.2 | 1114.0 | 1336253 |
| `edge_iiot` | 13 | 37.1% -> 4.3% | 4.2% -> 18.8% | +1.96 | +3.32 | +2.83 | 1509.3 | 1517.2 | 1748363 |
| `edge_iiot` | 29 | 30.4% -> 4.0% | 3.6% -> 14.4% | +0.74 | +0.32 | -0.32 | 1485.8 | 1488.4 | 1719383 |
| `edge_iiot` | 47 | 32.5% -> 5.0% | 3.3% -> 14.4% | +0.99 | +2.78 | +0.15 | 1485.4 | 1486.2 | 1717347 |
