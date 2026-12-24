# Protocol v7 Wire Overhead & Golomb-Rice Savings Audit

- **Zero-training audit:** 15/15 frozen golden codec vectors verified (107/107 assertions); 27 representative supports × 3 bit-widths = 81 exact framing rows.
- **Codec constants:** 384-bit (48 B) base header; 32-bit (4 B) `scale_a` for 1b/4b or 64-bit (8 B) dual scales for 2b; optional 32-bit (4 B) guard scale; CRC-32 inside the 24-byte `HCP3` envelope header; 4-byte big-endian TCP length prefix.
- **Transport naming note:** The audit brief calls the TCP envelope `HCP2`; this repository implements the frozen 24-byte `HCP3` envelope behind a 4-byte BE TCP length prefix. CRC-32 is part of the 24-byte `HCP3` envelope header, not the 48-byte codec header.

## 1. Exact Wire-Bit Formulas

| Component | Formula |
|---|---|
| `wire_bits_update_general` | 384 (header) + 32*(1 + [b==2] + [guard]) + index_bits + k*b; index_bits = 0 dense, Golomb-Rice delta-index bits if <= bitmask, else d-bit raw bitmask |
| `controller_index_bound` | min(k * ceil(log2(d)), d) + k*b |
| `golomb_rice_index_bits` | sum(floor(delta_j / 2^p) + 1 + p), deltas=[i0, i1-i0-1, ...], p=floor(log2(0.69*d/k)) |
| `raw_bitmask_index_bits` | d |
| `explicit_uint16_index_bits` | 16*k (exact for d <= 65535) |
| `no_update_wire_bits` | 384 + 1 marker bit = 385 (49 bytes with padding) |
| `frame_bytes` | ceil(wire_bits/8) with trailing zero padding |
| `tcp_framed_total_bytes` | 4 (BE TCP length prefix) + 24 (HCP3 envelope header incl. CRC-32) + frame_bytes |

## 2. Golden Vector Audit (`15` Frozen Vectors)

| Vector | Kind / Arm | `b` | `d` | `k` | Mode | Wire bits | Frame B | GR bits | Mask `d` | Explicit `16k` | GR save vs Mask | GR save vs `16k` | TCP total B | Checks |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v01_uci_smooth_rd` | controller / `sp_1b` | 1 | 19238 | 385 | golomb_rice | 3543 | 443 | 2742 | 19238 | 6160 | +85.75% | +55.49% | 471 | PASS |
| `v02_uci_flat_sign` | controller / `dense_1b` | 1 | 19238 | 19238 | dense | 19654 | 2457 | - | 19238 | 307808 | - | - | 2485 | PASS |
| `v03_edge_single_spike_2b` | controller / `dense_2b` | 2 | 15247 | 15247 | dense | 30942 | 3868 | - | 15247 | 243952 | - | - | 3896 | PASS |
| `v04_edge_heavy_4b` | controller / `sp_1b` | 1 | 15247 | 762 | golomb_rice | 5779 | 723 | 4601 | 15247 | 12192 | +69.82% | +62.26% | 751 | PASS |
| `v05_wisdm_deep_fade_no_update` | controller / `no_update` | 0 | 11218 | 0 | none | 385 | 49 | - | - | - | - | - | 77 | PASS |
| `v06_wisdm_zero_residual` | controller / `no_update` | 0 | 11218 | 0 | none | 385 | 49 | - | - | - | - | - | 77 | PASS |
| `v07_wisdm_subnormal_zero_norm` | controller / `no_update` | 0 | 11218 | 0 | none | 385 | 49 | - | - | - | - | - | 77 | PASS |
| `v08_wisdm_tiny_values` | controller / `dense_2b` | 2 | 11218 | 11218 | dense | 22884 | 2861 | - | 11218 | 179488 | - | - | 2889 | PASS |
| `v09_uci_exact_magnitude_ties` | controller / `sp_1b` | 1 | 19238 | 1896 | golomb_rice | 8000 | 1000 | 5688 | 19238 | 30336 | +70.43% | +81.25% | 1028 | PASS |
| `v10_uci_budget_capped_k` | controller / `sp_2b` | 2 | 19238 | 392 | golomb_rice | 3997 | 500 | 2765 | 19238 | 6272 | +85.63% | +55.92% | 528 | PASS |
| `v11_edge_sparse_spikes_1b` | controller / `sp_4b` | 4 | 15247 | 59 | golomb_rice | 1240 | 155 | 588 | 15247 | 944 | +96.14% | +37.71% | 183 | PASS |
| `v12_edge_smooth_dense_2b` | controller / `dense_2b` | 2 | 15247 | 15247 | dense | 30942 | 3868 | - | 15247 | 243952 | - | - | 3896 | PASS |
| `v13_wisdm_energy_infeasible` | controller / `no_update` | 0 | 11218 | 0 | none | 385 | 49 | - | - | - | - | - | 77 | PASS |
| `v14_wisdm_bitmask_crossover` | direct_codec / `sp_1b` | 1 | 11218 | 3800 | raw_bitmask | 15434 | 1930 | 11219 | 11218 | 60800 | -0.01% | +81.55% | 1958 | PASS |
| `v15_edge_guard_alpha` | direct_codec / `sp_1b` | 1 | 15247 | 200 | golomb_rice | 2246 | 281 | 1598 | 15247 | 3200 | +89.52% | +50.06% | 309 | PASS |

### Golden Vector Framing Breakdown (Exact % of TCP-Framed `HCP3` Total)

| Vector | Base Header % | Scale % | Guard % | Marker % | Index % | Values % | Padding % | CRC-32 % | Envelope Header % | TCP Prefix % | Envelope Total % | Total TCP B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v01_uci_smooth_rd` | 10.191% | 0.849% | 0.000% | 0.000% | 72.771% | 10.218% | 0.027% | 0.849% | 5.096% | 0.849% | 5.945% | 471 |
| `v02_uci_flat_sign` | 1.932% | 0.161% | 0.000% | 0.000% | 0.000% | 96.771% | 0.010% | 0.161% | 0.966% | 0.161% | 1.127% | 2485 |
| `v03_edge_single_spike_2b` | 1.232% | 0.205% | 0.000% | 0.000% | 0.000% | 97.838% | 0.006% | 0.103% | 0.616% | 0.103% | 0.719% | 3896 |
| `v04_edge_heavy_4b` | 6.391% | 0.533% | 0.000% | 0.000% | 76.581% | 12.683% | 0.083% | 0.533% | 3.196% | 0.533% | 3.728% | 751 |
| `v05_wisdm_deep_fade_no_update` | 62.338% | 0.000% | 0.000% | 0.162% | 0.000% | 0.000% | 1.136% | 5.195% | 31.169% | 5.195% | 36.364% | 77 |
| `v06_wisdm_zero_residual` | 62.338% | 0.000% | 0.000% | 0.162% | 0.000% | 0.000% | 1.136% | 5.195% | 31.169% | 5.195% | 36.364% | 77 |
| `v07_wisdm_subnormal_zero_norm` | 62.338% | 0.000% | 0.000% | 0.162% | 0.000% | 0.000% | 1.136% | 5.195% | 31.169% | 5.195% | 36.364% | 77 |
| `v08_wisdm_tiny_values` | 1.661% | 0.277% | 0.000% | 0.000% | 0.000% | 97.075% | 0.017% | 0.138% | 0.831% | 0.138% | 0.969% | 2889 |
| `v09_uci_exact_magnitude_ties` | 4.669% | 0.389% | 0.000% | 0.000% | 69.163% | 23.054% | 0.000% | 0.389% | 2.335% | 0.389% | 2.724% | 1028 |
| `v10_uci_budget_capped_k` | 9.091% | 1.515% | 0.000% | 0.000% | 65.459% | 18.561% | 0.071% | 0.758% | 4.545% | 0.758% | 5.303% | 528 |
| `v11_edge_sparse_spikes_1b` | 26.230% | 2.186% | 0.000% | 0.000% | 40.164% | 16.120% | 0.000% | 2.186% | 13.115% | 2.186% | 15.301% | 183 |
| `v12_edge_smooth_dense_2b` | 1.232% | 0.205% | 0.000% | 0.000% | 0.000% | 97.838% | 0.006% | 0.103% | 0.616% | 0.103% | 0.719% | 3896 |
| `v13_wisdm_energy_infeasible` | 62.338% | 0.000% | 0.000% | 0.162% | 0.000% | 0.000% | 1.136% | 5.195% | 31.169% | 5.195% | 36.364% | 77 |
| `v14_wisdm_bitmask_crossover` | 2.451% | 0.204% | 0.000% | 0.000% | 71.616% | 24.259% | 0.038% | 0.204% | 1.226% | 0.204% | 1.430% | 1958 |
| `v15_edge_guard_alpha` | 15.534% | 1.294% | 1.294% | 0.000% | 64.644% | 8.091% | 0.081% | 1.294% | 7.767% | 1.294% | 9.061% | 309 |

## 3. Representative Sparse Supports: Golomb-Rice vs. Bitmask vs. Explicit `uint16`

| `d` | `k/d` | Support | `k` | GR index bits | Raw Mask (`d`) | Explicit `16k` | Codec-selected bits | Codec mode | GR save vs Mask | GR save vs `16k` |
|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---:|
| 11218 | 0.02 | even_spread | 224 | 1567 | 11218 | 3584 | 1567 | golomb_rice | +86.03% | +56.28% |
| 11218 | 0.02 | random_uniform | 224 | 1584 | 11218 | 3584 | 1584 | golomb_rice | +85.88% | +55.80% |
| 11218 | 0.02 | clustered_blocks | 224 | 1680 | 11218 | 3584 | 1680 | golomb_rice | +85.02% | +53.12% |
| 11218 | 0.05 | even_spread | 561 | 3364 | 11218 | 8976 | 3364 | golomb_rice | +70.01% | +62.52% |
| 11218 | 0.05 | random_uniform | 561 | 3350 | 11218 | 8976 | 3350 | golomb_rice | +70.14% | +62.68% |
| 11218 | 0.05 | clustered_blocks | 561 | 3569 | 11218 | 8976 | 3569 | golomb_rice | +68.19% | +60.24% |
| 11218 | 0.10 | even_spread | 1122 | 5608 | 11218 | 17952 | 5608 | golomb_rice | +50.01% | +68.76% |
| 11218 | 0.10 | random_uniform | 1122 | 5494 | 11218 | 17952 | 5494 | golomb_rice | +51.03% | +69.40% |
| 11218 | 0.10 | clustered_blocks | 1122 | 5883 | 11218 | 17952 | 5883 | golomb_rice | +47.56% | +67.23% |
| 15247 | 0.02 | even_spread | 305 | 2134 | 15247 | 4880 | 2134 | golomb_rice | +86.00% | +56.27% |
| 15247 | 0.02 | random_uniform | 305 | 2167 | 15247 | 4880 | 2167 | golomb_rice | +85.79% | +55.59% |
| 15247 | 0.02 | clustered_blocks | 305 | 2292 | 15247 | 4880 | 2292 | golomb_rice | +84.97% | +53.03% |
| 15247 | 0.05 | even_spread | 762 | 4570 | 15247 | 12192 | 4570 | golomb_rice | +70.03% | +62.52% |
| 15247 | 0.05 | random_uniform | 762 | 4544 | 15247 | 12192 | 4544 | golomb_rice | +70.20% | +62.73% |
| 15247 | 0.05 | clustered_blocks | 762 | 4855 | 15247 | 12192 | 4855 | golomb_rice | +68.16% | +60.18% |
| 15247 | 0.10 | even_spread | 1525 | 7623 | 15247 | 24400 | 7623 | golomb_rice | +50.00% | +68.76% |
| 15247 | 0.10 | random_uniform | 1525 | 7450 | 15247 | 24400 | 7450 | golomb_rice | +51.14% | +69.47% |
| 15247 | 0.10 | clustered_blocks | 1525 | 7998 | 15247 | 24400 | 7998 | golomb_rice | +47.54% | +67.22% |
| 19238 | 0.02 | even_spread | 385 | 2694 | 19238 | 6160 | 2694 | golomb_rice | +86.00% | +56.27% |
| 19238 | 0.02 | random_uniform | 385 | 2732 | 19238 | 6160 | 2732 | golomb_rice | +85.80% | +55.65% |
| 19238 | 0.02 | clustered_blocks | 385 | 2897 | 19238 | 6160 | 2897 | golomb_rice | +84.94% | +52.97% |
| 19238 | 0.05 | even_spread | 962 | 5770 | 19238 | 15392 | 5770 | golomb_rice | +70.01% | +62.51% |
| 19238 | 0.05 | random_uniform | 962 | 5731 | 19238 | 15392 | 5731 | golomb_rice | +70.21% | +62.77% |
| 19238 | 0.05 | clustered_blocks | 962 | 6125 | 19238 | 15392 | 6125 | golomb_rice | +68.16% | +60.21% |
| 19238 | 0.10 | even_spread | 1924 | 9618 | 19238 | 30784 | 9618 | golomb_rice | +50.01% | +68.76% |
| 19238 | 0.10 | random_uniform | 1924 | 9449 | 19238 | 30784 | 9449 | golomb_rice | +50.88% | +69.31% |
| 19238 | 0.10 | clustered_blocks | 1924 | 10095 | 19238 | 30784 | 10095 | golomb_rice | +47.53% | +67.21% |

## 4. Representative Exact Framing Grid (`random_uniform` Supports, All Bit-Widths)

| `d` | `k/d` | `b` | `k` | Codec index bits | Total wire bits | Frame B | Base Header % | Scale % | Index % | Values % | Padding % | CRC-32 % | Envelope Header % | TCP Prefix % | TCP Total B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11218 | 0.02 | 1 | 224 | 1584 | 2224 | 278 | 15.69% | 1.31% | 64.71% | 9.15% | 0.00% | 1.31% | 7.84% | 1.31% | 306 |
| 11218 | 0.02 | 2 | 224 | 1584 | 2480 | 310 | 14.20% | 2.37% | 58.58% | 16.57% | 0.00% | 1.18% | 7.10% | 1.18% | 338 |
| 11218 | 0.02 | 4 | 224 | 1584 | 2896 | 362 | 12.31% | 1.03% | 50.77% | 28.72% | 0.00% | 1.03% | 6.15% | 1.03% | 390 |
| 11218 | 0.05 | 1 | 561 | 3350 | 4327 | 541 | 8.44% | 0.70% | 73.59% | 12.32% | 0.02% | 0.70% | 4.22% | 0.70% | 569 |
| 11218 | 0.05 | 2 | 561 | 3350 | 4920 | 615 | 7.47% | 1.24% | 65.12% | 21.81% | 0.00% | 0.62% | 3.73% | 0.62% | 643 |
| 11218 | 0.05 | 4 | 561 | 3350 | 6010 | 752 | 6.15% | 0.51% | 53.69% | 35.96% | 0.10% | 0.51% | 3.08% | 0.51% | 780 |
| 11218 | 0.10 | 1 | 1122 | 5494 | 7032 | 879 | 5.29% | 0.44% | 75.72% | 15.46% | 0.00% | 0.44% | 2.65% | 0.44% | 907 |
| 11218 | 0.10 | 2 | 1122 | 5494 | 8186 | 1024 | 4.56% | 0.76% | 65.28% | 26.66% | 0.07% | 0.38% | 2.28% | 0.38% | 1052 |
| 11218 | 0.10 | 4 | 1122 | 5494 | 10398 | 1300 | 3.61% | 0.30% | 51.71% | 42.24% | 0.02% | 0.30% | 1.81% | 0.30% | 1328 |
| 15247 | 0.02 | 1 | 305 | 2167 | 2888 | 361 | 12.34% | 1.03% | 69.63% | 9.80% | 0.00% | 1.03% | 6.17% | 1.03% | 389 |
| 15247 | 0.02 | 2 | 305 | 2167 | 3225 | 404 | 11.11% | 1.85% | 62.70% | 17.65% | 0.20% | 0.93% | 5.56% | 0.93% | 432 |
| 15247 | 0.02 | 4 | 305 | 2167 | 3803 | 476 | 9.52% | 0.79% | 53.75% | 30.26% | 0.12% | 0.79% | 4.76% | 0.79% | 504 |
| 15247 | 0.05 | 1 | 762 | 4544 | 5722 | 716 | 6.45% | 0.54% | 76.34% | 12.80% | 0.10% | 0.54% | 3.23% | 0.54% | 744 |
| 15247 | 0.05 | 2 | 762 | 4544 | 6516 | 815 | 5.69% | 0.95% | 67.38% | 22.60% | 0.06% | 0.47% | 2.85% | 0.47% | 843 |
| 15247 | 0.05 | 4 | 762 | 4544 | 8008 | 1001 | 4.66% | 0.39% | 55.20% | 37.03% | 0.00% | 0.39% | 2.33% | 0.39% | 1029 |
| 15247 | 0.10 | 1 | 1525 | 7450 | 9391 | 1174 | 3.99% | 0.33% | 77.48% | 15.86% | 0.01% | 0.33% | 2.00% | 0.33% | 1202 |
| 15247 | 0.10 | 2 | 1525 | 7450 | 10948 | 1369 | 3.44% | 0.57% | 66.66% | 27.29% | 0.04% | 0.29% | 1.72% | 0.29% | 1397 |
| 15247 | 0.10 | 4 | 1525 | 7450 | 13966 | 1746 | 2.71% | 0.23% | 52.49% | 42.98% | 0.01% | 0.23% | 1.35% | 0.23% | 1774 |
| 19238 | 0.02 | 1 | 385 | 2732 | 3533 | 442 | 10.21% | 0.85% | 72.66% | 10.24% | 0.08% | 0.85% | 5.11% | 0.85% | 470 |
| 19238 | 0.02 | 2 | 385 | 2732 | 3950 | 494 | 9.20% | 1.53% | 65.42% | 18.44% | 0.05% | 0.77% | 4.60% | 0.77% | 522 |
| 19238 | 0.02 | 4 | 385 | 2732 | 4688 | 586 | 7.82% | 0.65% | 55.62% | 31.35% | 0.00% | 0.65% | 3.91% | 0.65% | 614 |
| 19238 | 0.05 | 1 | 962 | 5731 | 7109 | 889 | 5.23% | 0.44% | 78.12% | 13.11% | 0.04% | 0.44% | 2.62% | 0.44% | 917 |
| 19238 | 0.05 | 2 | 962 | 5731 | 8103 | 1013 | 4.61% | 0.77% | 68.82% | 23.10% | 0.01% | 0.38% | 2.31% | 0.38% | 1041 |
| 19238 | 0.05 | 4 | 962 | 5731 | 9995 | 1250 | 3.76% | 0.31% | 56.05% | 37.64% | 0.05% | 0.31% | 1.88% | 0.31% | 1278 |
| 19238 | 0.10 | 1 | 1924 | 9449 | 11789 | 1474 | 3.20% | 0.27% | 78.64% | 16.01% | 0.02% | 0.27% | 1.60% | 0.27% | 1502 |
| 19238 | 0.10 | 2 | 1924 | 9449 | 13745 | 1719 | 2.75% | 0.46% | 67.61% | 27.53% | 0.05% | 0.23% | 1.37% | 0.23% | 1747 |
| 19238 | 0.10 | 4 | 1924 | 9449 | 17561 | 2196 | 2.16% | 0.18% | 53.11% | 43.26% | 0.04% | 0.18% | 1.08% | 0.18% | 2224 |

### Grid Summary

- **Exact rows in JSON:** 81 framing rows across `3` dimensions × `3` `k/d` ratios × `3` support patterns × `3` bit-widths.
- **Golomb-Rice saving vs. explicit `uint16` list:** `52.97%` to `69.47%`.
- **Golomb-Rice saving vs. raw `d`-bit mask:** `47.53%` to `86.03%` (the codec falls back to the raw `d`-bit mask whenever Golomb-Rice exceeds `d` bits, as exercised by golden vector `v14_wisdm_bitmask_crossover`).
- **Note:** For `2b` frames the exact `scale` column is 8 bytes (dual `scale_a` + `scale_b`); for `1b`/`4b` it is 4 bytes. A triggered `alpha_guard` adds 4 bytes (covered by golden vector `v15_edge_guard_alpha`).
