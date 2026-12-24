# Clipped vs. Unclipped Dual-Init 2-Bit Snapshot Replay

- Compares unclipped Dual-Init `2-bit` (`M = max(|v|)`) against both subset linear `np.quantile(|vals_k|, 0.999)` and full-vector `np.quantile(|r_np|, 0.999)` (now used by `heterocomp_clipped_2b`) on identical residuals.
- Fixes the prior silent no-op bug where `math.ceil(0.999 * k) == k` whenever `k <= 1000`.

| Snapshot | `d` | `k` | Clipped (`full q99.9`) | Unclipped `delta` | Subset `q99.9` `delta` | Full-Vec `q99.9` `delta` | Full-Vec `Δdelta` | Max `|Δq|` (Full) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `edge_single_spike_100` | 15247 | 305 | 1 | 1.00000 | 0.90760 | 0.00020 | -0.99980 | 99.9900 |
| `edge_multi_spike_20` | 15247 | 305 | 16 | 0.82260 | 0.82215 | 0.56180 | -0.26080 | 12.6270 |
| `uci_student_t_df2p5` | 19238 | 385 | 20 | 0.86442 | 0.86438 | 0.81656 | -0.04786 | 5.2643 |
| `wisdm_student_t_df2p5` | 11218 | 224 | 12 | 0.91743 | 0.92256 | 0.89889 | -0.01855 | 13.8945 |
| `edge_gaussian_smooth` | 15247 | 305 | 16 | 0.98621 | 0.98621 | 0.98619 | -0.00002 | 0.0127 |
