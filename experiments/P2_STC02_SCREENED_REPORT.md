# Protocol v7 Audit Control: `stc_capped_gr_02_screened` (30 Valid Runs)

- Verified `30/30` completed `stc_capped_gr_02_screened` runs (`50kbps_extreme` + `100kbps_tight`, `track_b alpha=0.1`, `3` datasets x `5` seeds) against `main` + `radios` (`stc_capped_gr_02` and `heterocomp`).
- **Mechanistic note:** On `wisdm`, `stc_capped_gr_02_screened` still targets full `k = 0.02*d` (`224` coords) unconditionally, so its `Lost %` (`1.88% / 0.88%`) and `Wasted KB` (`14.6 / 6.8 KB`) remain **identical** to unscreened `stc_capped_gr_02`. It only abstains (`1.25% / 0.65%`) on ultra-deep-fade small-`k` rounds that otherwise failed the `3.0 J` energy cap (`E_drop: 2.33%->1.89%`, `1.26%->1.01%`).
- Archived `main`/`radios` rows predate the `transmitted_total_bytes` ledger field, so matched-byte Val uses `sim_cum_bytes`.

## 1. 3-Way Stratum Summary (`stc_02` vs. `stc_02_screened` vs. `heterocomp`)

| Radio | Dataset | Method | Val EMA | Test | Total KB | Abst % | Lost % | E-Drop % | Wasted KB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 50kbps_extreme | uci_har | `stc_capped_gr_02` | 0.9376 | 0.9001 | 1691.0 | 0.00% | 1.80% | 0.00% | 19.1 |
| 50kbps_extreme | uci_har | `stc_capped_gr_02_screened` | 0.9408 | 0.9114 | 1654.6 | 2.83% | 1.65% | 0.00% | 17.8 |
| 50kbps_extreme | uci_har | `heterocomp` | 0.9440 | 0.9051 | 1777.2 | 1.55% | 1.66% | 0.00% | 20.8 |
| 50kbps_extreme | wisdm | `stc_capped_gr_02` | 0.4544 | 0.4842 | 1038.0 | 0.00% | 1.88% | 2.33% | 14.6 |
| 50kbps_extreme | wisdm | `stc_capped_gr_02_screened` | 0.4526 | 0.4799 | 1037.0 | 1.25% | 1.88% | 1.89% | 14.6 |
| 50kbps_extreme | wisdm | `heterocomp` | 0.4471 | 0.4874 | 1082.5 | 3.40% | 0.39% | 1.83% | 3.9 |
| 50kbps_extreme | edge_iiot | `stc_capped_gr_02` | 0.3618 | 0.3751 | 1387.8 | 0.00% | 1.42% | 0.00% | 13.1 |
| 50kbps_extreme | edge_iiot | `stc_capped_gr_02_screened` | 0.3618 | 0.3751 | 1387.8 | 0.00% | 1.42% | 0.00% | 13.1 |
| 50kbps_extreme | edge_iiot | `heterocomp` | 0.3681 | 0.3755 | 1472.4 | 0.03% | 1.59% | 0.00% | 15.9 |
| 100kbps_tight | uci_har | `stc_capped_gr_02` | 0.9426 | 0.9037 | 1723.8 | 0.00% | 0.89% | 0.00% | 9.8 |
| 100kbps_tight | uci_har | `stc_capped_gr_02_screened` | 0.9389 | 0.8992 | 1704.6 | 1.47% | 0.82% | 0.00% | 9.2 |
| 100kbps_tight | uci_har | `heterocomp` | 0.9449 | 0.9064 | 1823.5 | 0.70% | 0.85% | 0.00% | 11.7 |
| 100kbps_tight | wisdm | `stc_capped_gr_02` | 0.4511 | 0.4866 | 1069.2 | 0.00% | 0.88% | 1.26% | 6.8 |
| 100kbps_tight | wisdm | `stc_capped_gr_02_screened` | 0.4488 | 0.4844 | 1068.6 | 0.65% | 0.88% | 1.01% | 6.8 |
| 100kbps_tight | wisdm | `heterocomp` | 0.4541 | 0.4856 | 1116.0 | 1.67% | 0.17% | 1.02% | 1.7 |
| 100kbps_tight | edge_iiot | `stc_capped_gr_02` | 0.3633 | 0.3714 | 1408.0 | 0.00% | 0.69% | 0.00% | 6.5 |
| 100kbps_tight | edge_iiot | `stc_capped_gr_02_screened` | 0.3633 | 0.3714 | 1408.0 | 0.00% | 0.69% | 0.00% | 6.5 |
| 100kbps_tight | edge_iiot | `heterocomp` | 0.3704 | 0.3839 | 1494.6 | 0.02% | 0.74% | 0.00% | 7.4 |

## 2. Pooled 30-Cell Pairwise Comparisons

- **`heterocomp` vs. `stc_capped_gr_02_screened` (Matched-Byte Val EMA):** **12/30** wins, **`-0.37` pp** (`p = 2.09e-01`)
- **`heterocomp` vs. `stc_capped_gr_02_screened` (Final Test):** **21/30** wins, **`+0.38` pp** (`p = 0.179`)
- **`stc_capped_gr_02_screened` vs. `stc_capped_gr_02` (Matched-Byte Val EMA):** **`-0.309` pp** (`p = 0.170`)
- **`stc_capped_gr_02_screened` vs. `stc_capped_gr_02` (Final Test):** **`+0.006` pp** (`p = 0.976`)
