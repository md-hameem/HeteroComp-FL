# 122-Paper Research Corpus and HeteroComp-FL Evidence Review

**Document Purpose:** Standalone research reference for **HeteroComp-FL**, reconciling the 122-record literature corpus (`prp (1).pdf`–`prp (122).pdf`), preserving paper-level evidence, providing a deduplicated SOTA comparison matrix, and formally testing and locking research gaps.\
**Corpus Cutoff:** October–November 2026 (latest dated records in corpus: `prp (115)` Oct 2026, `prp (118)` Oct 2026, `prp (110)` Apr 2026, `prp (111)` Mar 2026, `prp (120)` May 2026).\
**Epistemic Rule:** Every claim in this document is strictly bounded by the evidence actually inspected in this review (**Full Text**, **Prior Analysis Digest**, or **Bibliographic / Cross-Reference Only**). Records not surfaced in the retrieval window are explicitly logged as **Unresolved / Missing Evidence in Current Context** rather than fabricated.

---

## 1. Corpus Verification, Accounting, and Project Scope

### 1.1 Corpus Accounting Reconciliation

| Category | Count | Details / Record Mapping |
| --- | ---: | --- |
| **Expected Total Records** | **122** | `prp (1).pdf` through `prp (122).pdf` |
| **Located — Full Text Inspected** | **12** | `prp (111)`–`prp (122)` (all 12 unique) |
| **Located — Prior Analysis Digest Inspected** | **50** | 48 unique papers + 2 exact duplicates (`prp (100)`, `prp (107)`) |
| **Located — Bibliographic / Cross-Ref Only** | **3** | `prp (87)` (FedDQ), `prp (96)` (MARINA), `prp (98)` (Karimireddy et al. 2019) |
| **Total Records Located in Current Context** | **65** | Represents **63 unique papers** + **2 exact duplicates** |
| **Unresolved / Missing Evidence in Current Context** | **57** | Previously digested in the prior literature-audit archive (Batches 1–10) but not surfaced in this retrieval window; explicitly logged in Section 2.3 |
| **Reconciliation Check** | **122 = 65 + 57** | **100% of 122 expected records accounted for; 0 fabricated entries** |

### 1.2 Duplicate Records and Publication Versions

| Original Record | Canonical Paper ID | Relationship / Version Note |
| --- | --- | --- |
| `prp (100).pdf` | `P042` (`prp (98).pdf`) | **Exact Duplicate:** Identical 22-page copy of Karimireddy et al., *Error Feedback Fixes SignSGD and other Gradient Compression Schemes* (ICML 2019, arXiv:1901.09847v2). Merged into `P042`. |
| `prp (107).pdf` | `P047` (`prp (105).pdf`) | **Exact Duplicate:** Identical 16-page copy of Greidi & Cohen, *Sparse Training for Federated Learning with Regularized Error Correction (FLARE)* (arXiv:2312.13795v2, Jul 2024). Merged into `P047`. |
| `prp (114).pdf` (`P055`) | Distinct from `P038` (`prp (87).pdf`) | **Journal Extension (Kept Separate):** `FedAQ` (arXiv Jun 2024) extends `FedDQ` (`prp (87)`, IEEE GLOBECOM 2022) from uplink-only descending quantization to **joint uplink descending + downlink ascending adaptive quantization** with new Theorem 1 and joint energy optimization. |
| `prp (113).pdf` (`P054`) | Distinct (conf. version not in corpus) | **Journal Extension:** `FL-CATE` (IEEE IoT-J Jan 2025) extends Vaishnav et al. (IEEE ICC 2023) by adding error compensation, convex/non-convex convergence proofs, non-convex MLP/CNN experiments, and bits/latency/energy cost models. |

### 1.3 Linked Index of Located Unique Papers (`P001`–`P063`)

| Paper ID | Orig. Rec. | Title (Short) | Year | Theme | Evidence Status |
| --- | --- | --- | ---: | --- | --- |
| [P001](#p001) | `prp (1)` | EF21-P and Friends: Bidirectional Compression | 2023 | EF & Compression Theory | Prior Analysis Digest |
| [P002](#p002) | `prp (3)` | PyramidFL: Fine-Grained Client Selection | 2022 | Client Selection & Sys-Het | Prior Analysis Digest |
| [P003](#p003) | `prp (4)` | UCI-HAR Smartphone Dataset | 2013 | IoT Benchmark Dataset | Prior Analysis Digest |
| [P004](#p004) | `prp (5)` | WISDM v2.0 Biometrics/HAR Dataset | 2019 | IoT Benchmark Dataset | Prior Analysis Digest |
| [P005](#p005) | `prp (6)` | Edge-IIoTset Cyber Security Dataset | 2022 | IoT Benchmark Dataset | Prior Analysis Digest |
| [P006](#p006) | `prp (9)` | Quantization in Federated Learning Survey | 2026 | Survey / Taxonomy | Prior Analysis Digest |
| [P007](#p007) | `prp (10)` | FL for Internet of Things Survey | 2021 | Survey / Taxonomy | Prior Analysis Digest |
| [P008](#p008) | `prp (11)` | FL: Challenges, Methods, Future Directions | 2020 | Survey / Taxonomy | Prior Analysis Digest |
| [P009](#p009) | `prp (12)` | Advances and Open Problems in FL | 2021 | Survey / Taxonomy | Prior Analysis Digest |
| [P010](#p010) | `prp (19)` | Flower: Friendly FL Framework | 2022 | FL Systems Framework | Prior Analysis Digest |
| [P011](#p011) | `prp (21)` | FjORD: Ordered Dropout for Het-FL | 2021 | Model-Heterogeneous FL | Prior Analysis Digest |
| [P012](#p012) | `prp (22)` | HeteroFL: Submatrix Width-Shrinking | 2021 | Model-Heterogeneous FL | Prior Analysis Digest |
| [P013](#p013) | `prp (23)` | Power-of-Choice Client Selection | 2022 | Client Selection & Theory | Prior Analysis Digest |
| [P014](#p014) | `prp (24)` | TimelyFL: Async Adaptive Partial Training | 2023 | Async & Partial Training | Prior Analysis Digest |
| [P015](#p015) | `prp (26)` | FedBalancer: Data & Pace Control | 2022 | Deadline & Sample Control | Prior Analysis Digest |
| [P016](#p016) | `prp (29)` | Oort: Guided Participant Selection | 2021 | Client Selection & Sys-Het | Prior Analysis Digest |
| [P017](#p017) | `prp (31)` | Better Theory for SGD in Nonconvex World | 2020 | Optimization Theory | Prior Analysis Digest |
| [P018](#p018) | `prp (32)` | Convergence of FedAvg on Non-IID Data | 2020 | Non-IID FL Theory | Prior Analysis Digest |
| [P019](#p019) | `prp (33)` | Federated Learning with Non-IID Data | 2018 | Non-IID Analysis | Prior Analysis Digest |
| [P020](#p020) | `prp (34)` | Measuring Non-IID Effects & FedAvgM | 2019 | Non-IID & Server Momentum | Prior Analysis Digest |
| [P021](#p021) | `prp (42)` | FedAvg: Comm-Efficient Deep Learning | 2017 | Foundational FL | Prior Analysis Digest |
| [P022](#p022) | `prp (43)` | Adaptive FL Compression in Uplink NOMA | 2020 | Wireless Deadline Comp. | Prior Analysis Digest |
| [P023](#p023) | `prp (44)` | EAFO: Adaptive Local Steps & Sparsity | 2022 | Adaptive Compression | Prior Analysis Digest |
| [P024](#p024) | `prp (45)` | Wireless FL: Digital vs. Analog | 2024 | Wireless FL Theory | Prior Analysis Digest |
| [P025](#p025) | `prp (49)` | FL over Energy Harvesting Wireless Nets | 2021 | Energy-Aware Wireless FL | Prior Analysis Digest |
| [P026](#p026) | `prp (52)` | Energy-Efficient FEEL (NOMA vs TDMA) | 2020 | Wireless Energy Opt. | Prior Analysis Digest |
| [P027](#p027) | `prp (53)` | Cost-Effective FL Design (K, E Opt.) | 2021 | Time-Energy FL Opt. | Prior Analysis Digest |
| [P028](#p028) | `prp (55)` | FL via Over-the-Air Computation (AirComp) | 2020 | Analog Wireless FL | Prior Analysis Digest |
| [P029](#p029) | `prp (57)` | ML at Wireless Edge: D-DSGD vs A-DSGD | 2020 | Wireless Compression | Prior Analysis Digest |
| [P030](#p030) | `prp (58)` | FL over Wireless Fading Channels | 2020 | Wireless Compression | Prior Analysis Digest |
| [P031](#p031) | `prp (67)` | CoCoFL: Partial Freezing & Quantization | 2023 | Compute/Comm-Aware FL | Prior Analysis Digest |
| [P032](#p032) | `prp (69)` | FedDST: Dynamic Sparse Training in FL | 2022 | Sparse Training FL | Prior Analysis Digest |
| [P033](#p033) | `prp (71)` | FedPM: Sparse Random Networks (<1 bpp) | 2023 | Probabilistic Mask FL | Prior Analysis Digest |
| [P034](#p034) | `prp (73)` | EDEN: Robust Heterogeneous-Bit DME | 2022 | Unbiased DME / Quant. | Prior Analysis Digest |
| [P035](#p035) | `prp (74)` | DRIVE: One-Bit DME | 2021 | Unbiased DME / Quant. | Prior Analysis Digest |
| [P036](#p036) | `prp (77)` | Structured & Sketched Updates for FL | 2017 | Foundational Compression | Prior Analysis Digest |
| [P037](#p037) | `prp (80)` | Gradient Dropping (Top-k + EF) | 2017 | Foundational Sparsification | Prior Analysis Digest |
| [P038](#p038) | `prp (87)` | FedDQ: Descending Quantization for FL | 2022 | Adaptive Quantization | Bibliographic / Cross-Ref |
| [P039](#p039) | `prp (91)` | FedCOM & FedCOMGATE | 2021 | Compressed Local-SGD | Prior Analysis Digest |
| [P040](#p040) | `prp (93)` | Sparse Ternary Compression (STC) | 2020 | Joint Sparse+Quant+EF | Prior Analysis Digest |
| [P041](#p041) | `prp (96)` | MARINA: Faster Non-Convex Compressed FL | 2021 | Variance-Reduced Comp. | Bibliographic / Cross-Ref |
| [P042](#p042) | `prp (98)`, `(100)` | Error Feedback Fixes SignSGD | 2019 | EF Theory | Bibliographic + Dup Log |
| [P043](#p043) | `prp (101)` | Sparsified SGD with Memory (MEM-SGD) | 2018 | EF & Sparsification Theory | Prior Analysis Digest |
| [P044](#p044) | `prp (102)` | Deep Gradient Compression (DGC) | 2018 | Sparsification + EF | Prior Analysis Digest |
| [P045](#p045) | `prp (103)` | QSGD: Gradient Quantization & Encoding | 2017 | Stochastic Quantization | Prior Analysis Digest |
| [P046](#p046) | `prp (104)` | Energy-Efficient Quantized FL for IoT | 2025 | Wireless Energy Quant. | Prior Analysis Digest |
| [P047](#p047) | `prp (105)`, `(107)` | FLARE: Sparse FL w/ Regularized EF | 2024 | Extreme Sparsity + EF | Prior Analysis Digest |
| [P048](#p048) | `prp (106)` | GradESTC: Spatio-Temporal Grad Corr. | 2026 | Low-Rank / SVD Comp. | Prior Analysis Digest |
| [P049](#p049) | `prp (108)` | Joint Sparsification & Quantization (ICCC) | 2024 | Joint Sparse+Quant Energy | Prior Analysis Digest |
| [P050](#p050) | `prp (109)` | TEASQ-Fed: Async Sparse+Quant FL | 2023 | Async Joint Compression | Prior Analysis Digest |
| [P051](#p051) | `prp (110)` | Freq-Domain Quant. & Client-Side Selection | 2026 | Adaptive Quantization | Prior Analysis Digest |
| [P052](#p052) | `prp (111)` | LAQ-HC: Lightweight Adaptive Quant. | 2026 | Adaptive Quantization | **Full Text Inspected** |
| [P053](#p053) | `prp (112)` | BiPruneFL: Binary Quant. & Pruning | 2025 | Binary Pruning + STC/BMC | **Full Text Inspected** |
| [P054](#p054) | `prp (113)` | FL-CATE: Comm-Adaptive Sparsification | 2025 | Cost-Adaptive Sparse+EF | **Full Text Inspected** |
| [P055](#p055) | `prp (114)` | FedAQ: Joint UL/DL Adaptive Quant. | 2024 | Bidirectional Adap. Quant. | **Full Text Inspected** |
| [P056](#p056) | `prp (115)` | FedHQ: Hybrid PTQ/QAT in FL | 2026 | Hybrid Quantization | **Full Text Inspected** |
| [P057](#p057) | `prp (116)` | KLMS: Adaptive Compression via Side Info | 2024 | Side-Info Importance Samp. | **Full Text Inspected** |
| [P058](#p058) | `prp (117)` | AdapComFL: Adaptive Sketch under Dyn BW | 2024 | Bandwidth-Adaptive Sketch | **Full Text Inspected** |
| [P059](#p059) | `prp (118)` | FedRIC: Hard-Deadline FL in Open RAN | 2026 | Hard-Deadline Wireless FL | **Full Text Inspected** |
| [P060](#p060) | `prp (119)` | ANC: Adaptive n-Ary Comp. & Wireless Opt. | 2024 | Wireless Joint Resource/Comp | **Full Text Inspected** |
| [P061](#p061) | `prp (120)` | FedAdaptQ: Adaptive Top-K + Layer Quant. | 2026 | Joint Sparse + Quant | **Full Text Inspected** |
| [P062](#p062) | `prp (121)` | adaMC: Auxiliary-Net Adaptive Sparsity | 2025 | Adaptive Sparsification | **Full Text Inspected** |
| [P063](#p063) | `prp (122)` | FedSparQ: Adaptive Sparse Quant. + EF | 2025 | Joint Sparse+Quant+EF | **Full Text Inspected** |

### 1.4 Working Definition of HeteroComp-FL (Extracted from Project Materials)

Extracted strictly from the project design blueprint (`docs/specs/heterocomp-fl-blueprint-v3.0.md`):

* **Working Title (Initial Draft; Superseded by Section 7 Path A Hardened):** *HeteroComp-FL: Deadline- and Energy-Aware Joint Sparsification and Quantization for Non-IID Federated IoT* — updated in Section 7 (Dec 14, 2026) to ***Online Mixed-Precision Top-$k$ Compression with Lossless Golomb-Rice Wire Coding for Deadline-Constrained Non-IID IoT Federated Learning***.
* **Target Venue:** *IEEE Internet of Things Journal* (8-page limit, subscription/\$0-APC route; backup: *Elsevier Ad Hoc Networks*).
* **Target Problem:** Single-tier synchronous Federated Learning over heterogeneous IoT edge devices with non-IID local data, varying compute speeds, varying instantaneous wireless uplink rates $R_i(t)$, a **hard per-round deadline** $T_{\max}$ ($T_i^{\text{comm}}(k_i, b_i) \le T_{\max}$ post-compute), and a **per-round device energy budget** $E_{\max,i}$ ($E_i(k_i, b_i) \le E_{\max,i}$).
* **Intended Mechanism (Spec v3.0 Audit-Hardened):**
  1. **Unified Bit Budget:** Each client computes $B_i^{\max} = \lfloor \min(B_i^{\text{time}}, B_i^{\text{eng}}) - 448 \rfloor$ locally without any server-side MINLP or resource-block optimizer.
  2. **Exact-Distortion Joint $(k_i, b_i)$ Selector:** Over discrete bit-widths $\mathcal{B} = \{2, 4, 8\}$, each client evaluates the feasible coordinate count $k_{\max}(b)$ under exact wire-bit index accounting ($\min(\lceil \log_2 d \rceil k, d)$ for index-list vs. bitmask crossover) and selects the $(k_i, b_i)$ pair minimizing **true measured compression distortion** $\|r_i^t - \hat{g}_i^t\|_2^2$ subject to $B_i^{\max}$ and a contraction guard $\delta_{\min} = 0.05$.
  3. **Error Feedback with Staleness Decay:** Local residual $e_i^t = r_i^t - \hat{g}_i^t$ with staleness decay $\rho_{\text{stale}} = 0.9$ across skipped/dropped rounds ($k_i = 0$).
  4. **Server Aggregation:** Standard sample-weighted averaging over active clients $\mathcal{S}_t$ (broken $\sum p_i \gamma_i^t$ denominator removed in Spec v3.0) with global norm clipping.
* **Evaluation Setting:**
  * **Datasets:** UCI-HAR (`P003`, 30 subjects, 6 classes), WISDM v2.0 (`P004`, 51 subjects, 18 classes, smartphone-only WISDM-P), Edge-IIoTset (`P005`, 61 features, 15 classes, Macro-F1 primary).
  * **Two-Track Partitioning:** Track A (natural subject/chunk splits) and Track B (scalability $N=100$, $K=20$, Dirichlet $\alpha \in \{0.1, 0.5\}$).
  * **Hardware Tiers:** Tier 1 (ESP32-S3 8 MB PSRAM), Tier 2 (Raspberry Pi Zero 2 W), Tier 3 (Jetson-class Gateway), with compact models ($\le 25\text{k}$ params) and Flower (`flwr 1.45.0`) + PyTorch.
  * **Primary Metrics:** Bytes-to-target accuracy ($\tau_{d,\alpha}$ calibrated to uncompressed FedAvg) under hard deadline, and deadline-miss rate.

---

## 2. Detailed Analysis of Every Unique Paper

### 2.1 Full-Text Inspected Papers (`P052`–`P063`)

#### <a id="p052"></a>P052 — LAQ-HC: Lightweight Adaptive Quantization Algorithms for Federated Learning With Heterogeneous Clients (`prp (111).pdf`)

1. **Citation and evidence:** Cui, H., Qu, Z., Ye, B., Tang, B., Zhuang, T., Wang, X., & Zeng, Y. (2026). *IEEE Transactions on Mobile Computing*, 25(3), 4409–4424. DOI: `10.1109/TMC.2025.3623984`. **Evidence:** Full text inspected (16 pp.).
2. **Problem and motivation:** Uniform quantization in wireless mobile FL ignores client bandwidth heterogeneity (causing straggler delays) and client data quality variations (over-compressing high-quality updates), while prior adaptive methods (`AdaGQ`, RL-based `R-Algorithm`) add heavy compute overhead.
3. **Contribution and method:** Models the relative loss-reduction ratio of quantization level $l(i)$ vs. 32-bit full precision as a client-invariant, slowly varying hyperbolic tangent curve $IQ(t, l(i)) = a \frac{e^{b 2^{l(i)}} - 1}{e^{c 2^{l(i)}} + 1} + d$ (Eq. 14), fitted from previous-round losses after a 1-client 4-level cold start. Defines client quality $q_{i,l(i)}^t = D_i F_i(w^t) IQ(t-1, l(i))$ and sorting score $flag_{i,l(i)} = [\alpha q_{i,l(i)}^t + (1-\alpha)B_i]/(l(i)\cdot s_i)$. Under a total bandwidth cap $S$, formulates client + bit-width selection as an NP-hard Grouped Knapsack Problem (Thm 1) solved greedily (Alg. 2). Proves $\mathcal{O}(1/T)$ strongly convex (Thm 2) and $\mathcal{O}(1/\sqrt{T})$ non-convex (Thms 3–4) convergence.
4. **Evaluation design:** Plato FL framework, $N=20$ clients, Non-IID Dirichlet $\text{Dir}=1$ (swept $0.1\text{–}1000$), $E=5$, BS=64, LR=0.01 (decay 0.998), $B_i \sim \mathcal{U}[4,20]$ Mbps, total bandwidth cap 80%. Datasets/models: EMNIST (LeNet-5), CIFAR-10 (ResNet-18), CIFAR-100 (ResNet-152), Tiny-ImageNet (Inception-v3). Baselines: QSGD (8-bit), AdaQuantFL, AdaGQ, R-Algorithm.
5. **Findings:** Under 80% bandwidth cap on CIFAR-100/ResNet-152 (Table II, p. 4422): at $\sigma_B^2=20$, LAQ-HC takes **4587.09 s** compute (1.90× vs QSGD 8715.48 s), **1917.70 s** runtime (1.66× vs QSGD 3183.38 s), and **130,109 MB** comm (1.13× vs QSGD); at extreme $\sigma_B^2=100$, achieves **2.43×** compute, **2.24×** runtime, and **2.02×** comm savings vs QSGD. Overall claims 56.74%–72.32% compute time, 80.57%–82.10% runtime, and 94.04%–98.11% comm overhead vs. latest adaptive baselines. Tolerates up to 20% dropout before accuracy drops (Fig. 10).
6. **Limitations and reproducibility:** *Author-acknowledged:* Needs cold-start fitting; future work to combine with sparsification. *Assessment:* Quantization-only (no sparsification, no error feedback); deterministic uniform min-max quantization in Alg. 1–2 contradicts unbiased QSGD assumption in Thms 2–4; no per-device energy model or hard per-round deadline $T_{\max}$; server-side GKP selection requires clients to upload metadata before training. No code link.
7. **Corpus relationships and project relevance:** Directly improves on `P045` (QSGD) and `AdaQuantFL`. Contrasts with **HeteroComp-FL**: LAQ-HC is server-selected quantization-only without sparsification, error feedback, or per-device $(T_{\max}, E_{\max})$ feasibility.

#### <a id="p053"></a>P053 — BiPruneFL: Computation and Communication Efficient Federated Learning With Binary Quantization and Pruning (`prp (112).pdf`)

1. **Citation and evidence:** Lee, S., & Jang, H. (2025). *IEEE Access*, 13, 42441–42456. DOI: `10.1109/ACCESS.2025.3547627`. **Evidence:** Full text inspected (16 pp.).
2. **Problem and motivation:** Edge IoT devices face simultaneous local compute (MACs) and bidirectional communication bottlenecks, yet prior methods apply pruning or quantization separately and rely on extensive weight training.
3. **Contribution and method:** Freezes random binarized weights $B=\text{sign}(W)$ at initialization and trains server-side real-valued pruning scores $S$ (Biprop) via single-iteration client backprop (no local score updates, offloading mask/gain computation to server and avoiding non-IID local drift). Upstream score gradients compressed via Sparse Ternary Compression (`STC`, $sp=0.01$) + error compensation + Golomb-Rice coding; downstream binary masks compressed via Binary Mask Compression (`BMC`, XOR delta vs. cached mask) + Golomb-Rice. Adds optional 1-bit activations, $k$-bit stochastic backprop gradients, and Iterative Weight Recycling ($r=0.2$ at $T/2$).
4. **Evaluation design:** EMNIST (Conv4, 2.0M, 3400 clients), CIFAR-10 (ResNet9, 6.6M, 500 clients, 2 classes/client), CIFAR-100 (ResNet18, 11.2M, 500 clients, 2 classes/client); $K=10$/round, BS=32, GroupNorm, 3 runs. Baselines: FedAvg, FedAdam, SignSGD, FedPM, FedMask, FedQNN. Metrics: Top-1 Acc, Up/Down Gb, training & inference BOPs.
5. **Findings:** Table 3 (p. 42452): On CIFAR-10, `BiPruneFL 1/32` achieves **83.41%** (vs FedAvg 81.88%, FedAdam 85.31%) with **88.1×** upstream (44.7 vs 3935.9 Gb) and **80.8×** downstream (48.7 vs 3935.9 Gb) compression and **3.9×** training BOPs reduction (**48.5×** inference BOPs). `BiPruneFL 1/1` reaches **79.22%** with **34.9×** training BOPs and **264.7×** inference BOPs reduction. On CIFAR-100, `1/32` hits **60.11%** vs FedAvg 56.18% (+3.93 pp) at **87.9×** upstream / **49.1×** downstream compression. With 4-bit gradients (Table 5), `1/32` hits 80.7% at 5.6× fewer BOPs.
6. **Limitations and reproducibility:** *Author-acknowledged:* Weight recycling sync cost omitted as minimal; 1/1 binarization incurs 2–5% accuracy drop. *Assessment:* Static fixed pruning ratio ($p=0.7$) and fixed STC sparsity ($sp=0.01$); no wireless channel, latency, or per-device energy/deadline adaptation; requires overparameterized models (2M–11.2M params) to contain winning random subnetworks, unsuitable for compact $\le 25\text{k}$ MCU models. No code link.
7. **Corpus relationships and project relevance:** Combines `P040` (STC) with Biprop and `P033` (FedPM) paradigm. Contrasts with **HeteroComp-FL**: static fixed-rate subnetwork search vs. dynamic per-client $(k_i, b_i)$ under hard $(T_{\max}, E_{\max})$.

#### <a id="p054"></a>P054 — FL-CATE: Communication-Adaptive-Gradient Sparsification for Federated Learning With Error Compensation (`prp (113).pdf`)

1. **Citation and evidence:** Vaishnav, S., Khirirat, S., & Magnússon, S. (2025). *IEEE Internet of Things Journal*, 12(2), 1137–1152. DOI: `10.1109/JIOT.2024.3490855`. **Evidence:** Full text inspected (16 pp.).
2. **Problem and motivation:** Static Top-$B$ or threshold sparsifiers require expensive pre-training grid search and fail to adapt to evolving gradient concentration and wireless protocol/packet overheads.
3. **Contribution and method:** Each client $i$ dynamically selects Top-$B$ sparsity $B_i^k \in \{1,\dots,d\}$ every round by maximizing $\text{Efficiency}_B(\Delta_i^k) = \frac{\|S_B(\Delta_i^k)\|^2 / \|\Delta_i^k\|^2}{\text{Cost}_B(\Delta_i^k)}$ (Eqs. 2–3), where $\text{Cost}_B$ models affine or IEEE 802.15.4 packetized bits, Shannon-Hartley energy, or TCP/ZMQ latency, paired with $T$ local SGD steps and local error compensation $e_i^{k+1} = \Delta_i^k + e_i^k - S_{B_i^k}(\Delta_i^k + e_i^k)$ (Alg. 1). Proves $\mathcal{O}(1/\sqrt{K})$ convergence for convex (Thm 1) and non-convex (Thm 2, under $\xi$-heterogeneity) objectives via perturbed iterate $z_k = x_k + \frac{1}{n}\sum e_k^i$.
4. **Evaluation design:** 9 experiments (Table I): 5 clients (scaled 5–25 in Exps 7–9), $T=5$, MNIST (LR, 2-layer MLP 700–500) and Fashion-MNIST (400k CNN), IEEE 802.15.4 packet model (133 B packet, 30 B overhead), SNR 30–50, 5 runs averaged. Baselines: FL-WS (FedAvg), grid-search-tuned FL-TBSE (threshold+EF), grid-search-tuned FL-CTSE (constant Top-$B$+EF).
5. **Findings:** Cuts communicated bits by **92.7%** (LR) / **87.5%** (MLP) vs FL-WS and **31.5%** / **54.6%** vs optimal static FL-CTSE (Figs. 2–3); cuts energy by **91.3%** / **89%** vs FL-WS and **55%** / **30%** vs FL-CTSE (Figs. 4–5); cuts latency by **94.2%** / **89.5%** vs FL-WS and **45.5%** / **58.1%** vs FL-CTSE (Figs. 6–7). Scales cleanly from 5 to 25 clients on Fashion-MNIST CNN (Fig. 8).
6. **Limitations and reproducibility:** *Author-acknowledged:* None formally listed. *Assessment:* FP32 sparsification only (no quantization, no joint $(k_i, b_i)$); optimizes an unconstrained efficiency ratio rather than enforcing **hard per-round deadlines $T_{\max}$ or energy caps $E_{\max}$**; evaluated only on small homogeneous IID setups (5–25 clients, full participation, MNIST/Fashion-MNIST). No code link.
7. **Corpus relationships and project relevance:** **Direct IEEE IoT-J 2025 precedent.** Strongest sparsification-only + EF wireless IoT baseline; **HeteroComp-FL** adds joint quantization $b_i$, hard $(T_{\max}, E_{\max})$ feasibility enforcement, partial participation, and harsh non-IID IoT benchmarks.

#### <a id="p055"></a>P055 — FedAQ: Communication-Efficient Federated Edge Learning via Joint Uplink and Downlink Adaptive Quantization (`prp (114).pdf`)

1. **Citation and evidence:** Qu, L., Song, S., & Tsui, C.-Y. (2024). *arXiv:2406.18156v1* (26 Jun 2024; journal extension of FedDQ `P038`, IEEE GLOBECOM 2022). **Evidence:** Full text inspected (31 pp.).
2. **Problem and motivation:** Prior adaptive quantization focuses only on uplink and heuristically uses increasing-trend bit-widths, ignoring downlink receiving/decoding energy and lacking theoretical optimality.
3. **Contribution and method:** Derives non-convex convergence bound with both uplink ($s_m^i$) and downlink ($s_m$) unbiased stochastic uniform quantization (Thm 1, Eq. 9). Minimizes the bound under total energy budget $E$ via Cauchy-Schwarz (Eqs. 10–26), proving optimal bin counts satisfy $R_m^i(\Delta w)/s_m^i = \alpha$ and $R_m(w)/s_m = \alpha/\sqrt{2n}$. Since local update range $R_m^i(\Delta w)$ shrinks while global weight range $R_m(w)$ grows over training (Fig. 2), proves **decreasing-trend uplink** and **increasing-trend downlink** quantization.
4. **Evaluation design:** IID splits, $n=10$ clients ($n=4$ for ResNet-18), full participation, $\tau=5$, BS=64, LR=0.01, momentum=0.5, $e_1=e_2=1\text{ pJ/b}$. Models/datasets: LeNet-300-100 (MNIST), Vanilla CNN (Fashion-MNIST), 7-layer CNN & ResNet-18 (CIFAR-10). Baselines: Fixed 8-bit (joint/DL), AdaQuantFL (UL).
5. **Findings:** Table II (Joint UL+DL): Saves **25.6%** (MNIST), **52.2%** (FMNIST, 2.80 vs 5.86 mJ at 91.3%), **44.2%** (7-layer CNN CIFAR-10), and **66.7%** (ResNet-18 CIFAR-10, 3.1 vs 9.3 mJ at 86.0%) energy vs fixed 8-bit at equal rounds. Table III (UL-only): Saves **18.6%–64.5%** energy vs AdaQuantFL with faster convergence. Table IV (DL-only): Saves **13.3%–66.0%** energy vs fixed 8-bit.
6. **Limitations and reproducibility:** *Author-acknowledged:* Full participation ($r=n$) assumed to isolate quantization error. *Assessment:* Strictly IID splits, 4–10 homogeneous clients, quantization-only (no sparsification, no EF), no wireless fading/deadline constraint; $\alpha$ in Eq. (25) depends on future ranges $R_m^i$ and is empirically tuned to $0.003\text{–}0.005$. No code link.
7. **Corpus relationships and project relevance:** Directly challenges increasing-trend uplink quantization (`AdaQuantFL`) and extends `P038` (FedDQ). Relevant to **HeteroComp-FL** for justifying theoretical range-aware bit allocation, though lacking sparsification, non-IID, and hard deadlines.

#### <a id="p056"></a>P056 — FedHQ: Hybrid Quantization for Federated Learning (`prp (115).pdf`)

1. **Citation and evidence:** Zheng, Z., Wang, Z., Yang, J., Cao, H., Mao, Z., Li, M., Chen, J., Zou, H., Liang, Y., & Chen, X. (2026). *arXiv:2505.11982v2* (27 Oct 2026). **Evidence:** Full text inspected (5 pp.).
2. **Problem and motivation:** Uniform Post-Training Quantization (PTQ) loses accuracy under non-IID data, whereas uniform Quantization-Aware Training (QAT) wastes local compute and causes straggler delays on memory/compute-constrained clients.
3. **Contribution and method:** Assigns each client either PTQ or QAT local training while keeping a shared INT8 communication format. Stage 1 (Coarse Initialization): computes normalized hardware-speed indicator $s_m$ (Eqs. 1–2) and local data-distribution spread indicator $a_m$ (from best of 9 fitted distributions, Eq. 3), then assigns PTQ/QAT via geometric right-triangle boundary $\xi s_m \ge (1-\xi) a_m$ with small-area fallback $A_m < \tau$ (Eq. 4, $\xi=0.2, \tau=0.0625$). Stage 2 (Fine-Grained Refinement): probes selected candidate flips via few-round training to correct suboptimal initial assignments.
4. **Evaluation design:** ResNet-18 on CIFAR-10, CIFAR-100, SVHN; $N=10$ clients, $E=5$, 50 rounds, BS=128, AdamW LR=$5\times 10^{-4}$, Dirichlet $\alpha=0.5$, INT8 communication, NVIDIA A6000 GPUs. Baselines: FedAQT (All-QAT), FedFQ (fine-grained), FedRH (random hybrid).
5. **Findings:** Table I (p. 4): FedHQ achieves **67.78%** (1.80× speedup vs FedAQT) on CIFAR-10, **46.35%** (**2.47×** speedup) on CIFAR-100, and **93.01%** (1.50× speedup, **+11.15 pp** vs FedFQ 81.86%) on SVHN. Init takes 1.7 min; refinement takes 14.2 min.
6. **Limitations and reproducibility:** *Author-acknowledged:* Validated only on 10-client ResNet-18; early-round probing rankings may not preserve final accuracy; data-indicator Spearman $\rho$ drops in late rounds (Fig. 6b). *Assessment:* Fixed INT8 communication format (does not reduce wireless payload beyond 8-bit, no sparsification, no EF, no wireless deadline/energy cap). No code link.
7. **Corpus relationships and project relevance:** Cites `P052` (LAQ-HC) and `P055` (FedAQ). Orthogonal to **HeteroComp-FL**: optimizes local PTQ vs. QAT compute rather than per-client wireless $(k_i, b_i)$ compression.

#### <a id="p057"></a>P057 — KLMS: Adaptive Compression in Federated Learning via Side Information (`prp (116).pdf`)

1. **Citation and evidence:** Isik, B., Pase, F., Gunduz, D., Koyejo, S., Weissman, T., & Zorzi, M. (2024). *AISTATS 2024*, PMLR 238. **Evidence:** Full text inspected (36 pp.).
2. **Problem and motivation:** Stochastic FL compressors (`FedPM`, `QSGD`, `QLSD`) send samples from client distributions $q_{\phi^{(t,n)}}$ without exploiting the server's naturally available global distribution $p_{\theta^{(t)}}$ as side information, wasting bitrate as $D_{\text{KL}}(q_{\phi^{(t,n)}} \| p_{\theta^{(t)}})$ shrinks during training.
3. **Contribution and method:** Uses shared randomness (`SEED_n`) to draw $K \simeq \exp(D_{\text{KL}}(q_\phi \| p_\theta))$ samples from $p_{\theta^{(t)}}$ at both client and server; client importance-weights samples by $q_\phi/p_\theta$, samples one index $k^*$, and transmits it in $\log_2 K$ bits (Fig. 1). Extends Chatterjee–Diaconis importance-sampling bounds to $N$ distributed clients (Thm 4.1). Adds **Adaptive Block Selection** (Alg. 6) adjusting block sizes so each block matches $D_{\text{KL}}^{\text{target}}$, eliminating fixed block-size tuning. Plugs into `FedPM`, `QSGD`, stochastic `SignSGD`, and `SGLD`.
4. **Evaluation design:** MNIST (CONV4, LeNet), EMNIST (CONV4), CIFAR-10 (CONV6), CIFAR-100 (ResNet-18), Stack Overflow; IID ($N=10$, full) and non-IID ($N=100, K=20$, $c_{\max}\in\{2,4,20,40\}$), 3 runs. Baselines: FedPM, QSGD, SignSGD, TernGrad, DRIVE, EDEN, MARINA, FedMask, DP-REC, QLSD.
5. **Findings:** Table 2 (Non-IID, p. 9): `FedPM-KLMS` hits **0.599–0.612** on CIFAR-10 at **0.016–0.073 bpp** (up to 62× lower than FedPM) and **0.480** on CIFAR-100 at **0.012 bpp** (**82×** lower than FedPM, **2,650×** overall compression vs 32-bit). `QSGD-KLMS` cuts QSGD bitrate by **10×** (0.014 bpp); `SignSGD-KLMS` cuts SignSGD by **56–66×**; `SGLD-KLMS` cuts QLSD by **5×** with higher accuracy (Fig. 3).
6. **Limitations and reproducibility:** *Author-acknowledged:* Exponential compute in $D_{\text{KL}}^{\text{target}}$ requires block partitioning; block-location updates add minor metadata overhead. *Assessment:* High client-side sampling/importance-weighting compute overhead for IoT MCUs; no wireless rate, hard deadline $T_{\max}$, or energy budget $E_{\max}$ controller. **Code:** `https://github.com/FrancescoPase/Federated-KLMS`.
7. **Corpus relationships and project relevance:** Extends `P033` (FedPM) and `P045` (QSGD); beats `P034` (EDEN) and `P035` (DRIVE) in bpp. Contrasts with **HeteroComp-FL**: information-theoretic stochastic-distribution coding vs. lightweight deterministic Top-$k$ + uniform quantization + EF under hard IoT deadlines.

#### <a id="p058"></a>P058 — AdapComFL: Communication-Efficient Federated Learning with Adaptive Compression under Dynamic Bandwidth (`prp (117).pdf`)

1. **Citation and evidence:** Zhuansun, Y., Li, D., Huang, X., & Sun, C. (2024). *arXiv:2405.03248v1* (6 May 2024). **Evidence:** Full text inspected (9 pp.).
2. **Problem and motivation:** Existing FL compression ignores both time-varying per-client bandwidth and cross-client bandwidth heterogeneity, causing slow clients to delay synchronous aggregation.
3. **Contribution and method:** Each client probes uplink bandwidth via `Iperf` during local training, predicts next-round bandwidth $b_i$ via a local 2-layer LSTM (256/128 units), computes uploadable volume $D_i = T b_i \log_2(1+\text{SNR})$ for target time $T=0.5\text{ s}$, and compresses gradients into an **elastic-row Count-Sketch** $S_i \in \mathbb{R}^{a_i \times b}$ with fixed columns $b$ and adaptive rows $a_i = \lfloor D_i / b \rfloor$ (Eq. 8). Resolves hash collisions via coefficient-of-variation ($\eta \le 0.5 \Rightarrow \text{mean}$, else $\max$, Eq. 9). Server zero-pads sketches to $a_{\max}$ rows and performs non-zero-count row-wise averaging (Eq. 13); clients decompress via median.
4. **Evaluation design:** Real 30-day Iperf bandwidth traces collected across 7 heterogeneous clients (PC/phone/mini-PC in 4 Chinese provinces) to BUPT server. Non-IID FEMNIST (ResNet-56, $b=60\text{k}$, $a_i\in[3,10]$) and Fashion-MNIST (ResNet-44, $b=50\text{k}$). Baselines: FedAvg, SketchFL (fixed 7 rows).
5. **Findings:** LSTM bandwidth prediction MAE $\approx 0.5$ MB (Fig. 5, Table II). On FEMNIST (Fig. 6), `AdapComFL` ($cr \approx 0.36$) beats `SketchFL` ($cr=0.49$) in accuracy and stability while keeping average uplink time near the **0.5 s** target (vs \~1.5 s SketchFL, \~3.2 s FedAvg). Similar gains on Fashion-MNIST ($cr \approx 0.41$, Fig. 7).
6. **Limitations and reproducibility:** *Author-acknowledged:* Very poor bandwidth clients can still exceed $T$ even at minimum rows. *Assessment:* No convergence proof; no error feedback; no quantization; no energy budget; running an online 2-layer 256/128-unit LSTM + Iperf probing during training is heavy for IoT MCUs; only 7 clients. No code link.
7. **Corpus relationships and project relevance:** Directly cited in `P062` (adaMC) and HeteroComp-FL's Literature Differentiation table. Contrasts elastic Count-Sketch + LSTM prediction with **HeteroComp-FL**'s exact-distortion $(k_i, b_i)$ + EF + hard $(T_{\max}, E_{\max})$ feasibility.

#### <a id="p059"></a>P059 — FedRIC: Heterogeneity-Aware Federated Learning with Hard Deadline Constraints in Open RAN (`prp (118).pdf`)

1. **Citation and evidence:** Al-Chaab, A., Younis, A., & Pompili, D. (2026). *IEEE ISAIA 2026* / *arXiv:2610.20530v1* (14 Oct 2026). **Evidence:** Full text inspected (6 pp.).
2. **Problem and motivation:** O-RAN Near-RT RIC control loops impose a hard **1 s** deadline; SDR testbed measurements (OAI 5G + USRP B210 + FlexRIC) show E2AP packets $>40$ KiB miss the 1 s deadline (Fig. 1b). Existing FL methods optimize eventual convergence rather than hard RIC deadlines under heterogeneous UE compute, traffic slices, and channels.
3. **Contribution and method:** Formulates an MINLP minimizing communication/compute cost and round latency under bandwidth, compute, and accuracy constraints (Eq. 4), decomposed into: (1) **UE Assignment (UA, Alg. 1):** slice-aware greedy knapsack maximizing participating UEs within $i_{ite}$ while boosting underrepresented slices (eMBB/uRLLC/mMTC); (2) **CBA:** $O(|M_u|)$ proportional compute $\theta_u$ and OFDM bandwidth $w_u^{[i]}$ allocation; (3) **Local Compressed AGD:** momentum updates with unbiased stochastic quantization descending from 16 to 2 bits over rounds (Thm 1, strongly convex); (4) **Hierarchical Aggregation:** 2-layer DU→CU (`FedRIC`) and 3-layer Edge→DU→CU (`FedRICE`).
4. **Evaluation design:** ColO-RAN dataset (18,329 snapshots, 50 RIC nodes, 64-unit LSTM KPI-violation detector) and Telecom Italia cellular dataset (10–100 UEs, Rayleigh fading). Baselines: FedAvg, QFedAvg, FedCOM.
5. **Findings:** On ColO-RAN (Fig. 3b), `FedRIC` hits **96.76%** accuracy in **0.81 s** and `FedRICE` hits **94.82%** in **0.79 s** (both meeting the 1 s Near-RT deadline), vs FedAvg 81.5% (2.75 s) and QFedAvg 77.8% (2.77 s). On Telecom Italia at 100 UEs (Fig. 4c), `FedRIC` cuts transmission volume to **1,000 Mbits** and `FedRICE` to **500 Mbits** vs FedAvg **5,200 Mbits** (5.2×–10.4× reduction) and FedCOM 1,800 Mbits.
6. **Limitations and reproducibility:** *Author-acknowledged:* Omits downlink delay; FedRICE adds one hop. *Assessment:* O-RAN-specific hierarchical infrastructure with server-side UA/CBA resource allocation; descending bit schedule is global/round-based rather than per-client joint $(k_i, b_i)$; no sparsification, no error feedback, no per-device energy budget; Thm 1 is strongly convex only. No code link.
7. **Corpus relationships and project relevance:** Benchmarks against `P039` (FedCOM) and `P021` (FedAvg). Cleanly differentiated from **HeteroComp-FL** (single-tier IoT, client-local online mixed-precision $(k_i, b_i)$ + Golomb-Rice + contractive EF under deadline constraints, no O-RAN hierarchy).

#### <a id="p060"></a>P060 — ANC: An Adaptive Compression and Communication Framework for Wireless Federated Learning (`prp (119).pdf`)

1. **Citation and evidence:** Yang, Y., Dang, S., & Zhang, Z. (2024). *IEEE Transactions on Mobile Computing*, 23(12), 10835–10854. DOI: `10.1109/TMC.2024.3382776`. **Evidence:** Full text inspected (20 pp.).
2. **Problem and motivation:** Dynamic wireless fading, co-channel interference, packet errors (PER), and edge energy/delay limits degrade wireless FL, yet prior methods cannot adapt compression order to channel conditions jointly with radio resource management.
3. **Contribution and method:** Jointly optimizes OFDMA RB assignment (Hungarian matching), optimal transmit power (closed-form Lambert-W, Thm 1, Eq. 15), client selection, and per-client **adaptive $n$-ary compression** ($s^1$ binary, $s^2$ ternary, $s^3$ quinary; Alg. 2) combined with fixed 10% Top-$k$ sparsification, Huffman coding, and scaled residual gradient accumulation ($\mu=0.1$, Eqs. 18–19). Selects $s_i \in \{s^1, s^2, s^3\}$ by minimizing expected Energy Per Bit $\Phi = \mathbb{E}[\frac{e_i}{Z(\Delta w_i)}(1-q_i)^{-1}]$ (Eq. 17) under energy ($r_e=0.03\text{ J}$) and delay ($r_1=0.5\text{ s}$) caps. Derives a PER-coupled strongly convex convergence bound (Thm 2).
4. **Evaluation design:** 15 clients within 500 m, 10 OFDMA RBs, Rayleigh fading, $B^U=1\text{ MHz}$, $P_{\max}=1\text{ W}$, $E=5$, 200 rounds, IID splits. Datasets/models: MNIST (246k LeNet-5 CNN) and CIFAR-10 (VGG16-SMALL). Baselines: Ideal FL, ProbComp-LPAC (1%), SBC, UVeQFed, ANC-random.
5. **Findings:** On MNIST (Figs. 5–7), `ANC` converges fastest to **\~90.8%** (vs UVeQFed \~87%, SBC \~90% slower) at \~150 Mbit cumulative bitstream (\~4× less than ProbComp-LPAC, \~40× less than Ideal FL) and retains **\~76%** accuracy at $-10\text{ dBm}$ uplink interference vs SBC \~35% and UVeQFed \~51% (Fig. 8). On CIFAR-10 VGG-16 (Figs. 12–14), `ANC` converges fastest (\~73.3%) at \~5,000 Mbit.
6. **Limitations and reproducibility:** *Author-acknowledged:* Strongly convex theory only; future work to reduce complexity and improve adaptivity. *Assessment:* Server-side centralized RB/power/client optimizer (Hungarian matching + CSI); **fixed 10% sparsity $\rho$** (only switches quantization order among binary/ternary/quinary, not joint $(k_i, b_i)$); **IID-only** evaluation on 15 clients. No code link.
7. **Corpus relationships and project relevance:** Directly contrasts with **HeteroComp-FL**: ANC uses server-side OFDMA resource allocation and fixed $\rho=0.1$ on IID data, whereas HeteroComp-FL performs client-local joint $(k_i, b_i)$ optimization under non-IID IoT splits without server RB control.

#### <a id="p061"></a>P061 — FedAdaptQ: Adaptive Communication-Efficient Federated Learning for IoT and Edge Devices (`prp (120).pdf`)

1. **Citation and evidence:** Hemmati, A., Abbasi, S., & Rahmani, A. M. (2026). *4th IEEE Int. Conf. on Distributed Computing and High Performance Computing (DCHPC 2026)*. DOI: `10.1109/DCHPC69296.2026.11517260`. **Evidence:** Full text inspected (6 pp.).
2. **Problem and motivation:** Static Top-$k$ and fixed-bit quantization fail to adapt to training phases and non-IID divergence in IoT FL, while advanced adaptive methods are too complex for lightweight IoT devices.
3. **Contribution and method:** Combines heuristic **Adaptive Top-$K$ Sparsification**—setting keep-ratio $K_i^t = \min(1, \alpha \frac{\text{var}(g_i^t)}{\text{avg\_var}_{\text{prev}}} + \beta \frac{F_i(w_t)}{\text{global\_loss}_{\text{est}}}) |\theta|$ (high early, 18%–40% late)—with uniform min-max **layer-wise quantization** (8-bit Conv, 4-bit FC; Eq. 3). No error feedback.
4. **Evaluation design:** **UCI HAR** dataset, CNN, 30 clients, Dirichlet $\alpha=0.5$, 50 rounds, $C=0.5$, Adam optimizer, Google Colab. Baseline: **FedAvg only**.
5. **Findings:** Reaches **92.17%** accuracy and **0.9173** F1 (vs FedAvg 91.38% / 0.9079) with lower loss (1.0423 vs 3.1206) and lower simulated per-round comm time (**306.29 s** vs FedAvg **474.65 s**, Fig. 4).
6. **Limitations and reproducibility:** *Author-acknowledged:* Evaluated only on UCI HAR; future work on CIFAR-10/100 and ResNet/MobileNet. *Assessment:* Purely heuristic with **no error feedback**, **no convergence analysis**, **no wireless rate/deadline/energy feasibility model**, and **no compression baselines** (only FedAvg); internal scale inconsistency between Fig. 4 (comm time 300–550 s) and Fig. 5 (total round time 18–28 s). No code link.
7. **Corpus relationships and project relevance:** Closest 2026 UCI-HAR adaptive sparse+quant baseline in HeteroComp-FL's evaluation plan; highlights the exact methodological rigor gap (EF, hard deadlines, energy caps, convergence theory, fair compression baselines) that **HeteroComp-FL** addresses.

#### <a id="p062"></a>P062 — adaMC: Adaptive Model Compression for Efficient Federated Learning in IoT Systems (`prp (121).pdf`)

1. **Citation and evidence:** Zhu, X., Wang, J., Sato, K., & Zheng, Z. (2025). *IEEE Internet of Things Journal*, 12(14), 26155–26168. DOI: `10.1109/JIOT.2025.3557861`. **Evidence:** Full text inspected (14 pp.).
2. **Problem and motivation:** Fixed-ratio sparsification degrades accuracy or wastes bandwidth, while convergence-bound-based adaptive compression (`Lamp`, `Adaptive TopK`) incurs high sequential latency after local training.
3. **Contribution and method:** Attaches local-only linear **auxiliary networks** $\Phi_{ij}$ to each main-network layer $L_{ij}$, trained in parallel via $L_1$-regularized FTRL while the main network trains via SGD. Zeroed auxiliary weights adaptively mask main-network parameters (element-wise for Conv, neuron-wise for FC; Figs. 5–7). Adds per-layer pre-activation **bias correction** (shifting/normalizing compressed layer outputs to match uncompressed expectations, Eq. 19) to restore unbiased gradient estimation ($\mathcal{O}(1/t')$ convergence, Thm 1).
4. **Evaluation design:** MNIST & Fashion-MNIST (10 clients), CIFAR-10 (5 clients), full participation, $T=1\text{–}2$, BS=32, LR=0.01, 100 rounds; MLP, Lightweight CNN (200k), Medium CNN (2.16M), VGG11-like (19.5M); IID + 4-class non-IID CIFAR-10. Baselines: Centralized, FedAvg, TopK, Lamp, Adaptive TopK.
5. **Findings:** Table IV–V (CIFAR-10): Medium CNN **77.25%** at **16.43%** nonzero params vs Adaptive TopK 74.53% (19.56%) and No Comp 80.07%; VGG11-like **80.16%** at **10.39%** nonzero vs Adaptive TopK 76.34% (14.94%) and No Comp 82.37%. FL 100-round accuracy (Fig. 13): MNIST 96.10% vs Adaptive TopK 92.52%; CIFAR-10 59.09% vs 54.03%. Overhead (Table III): +2 MB storage, +0.0031 s parallel latency (vs +0.1023 s Adaptive TopK).
6. **Limitations and reproducibility:** *Author-acknowledged:* Requires extra local storage for auxiliary nets; future work on Transformers/ResNet. *Assessment:* FP32 sparsification-only (no quantization); no hard wireless deadline or energy budget; full participation on only 5–10 clients; Thm 1 relies on an approximate unbiasedness assumption after bias correction. No code link.
7. **Corpus relationships and project relevance:** **Direct IEEE IoT-J 2025 precedent** (cites `P058` AdapComFL). Contrasts auxiliary-network FP32 sparsification against **HeteroComp-FL**'s zero-auxiliary-network joint $(k_i, b_i)$ compression under hard $(T_{\max}, E_{\max})$.

#### <a id="p063"></a>P063 — FedSparQ: Adaptive Sparse Quantization with Error Feedback for Robust & Efficient Federated Learning (`prp (122).pdf`)

1. **Citation and evidence:** Medjadji, C., Alawadi, S., Awaysheh, F. M., Leduc, G., Kubler, S., & Le Traon, Y. (2025). *arXiv:2511.05591v1* (5 Nov 2025). **Evidence:** Full text inspected (10 pp.).
2. **Problem and motivation:** Static Top-$k$ and fixed-bit quantization require manual tuning and degrade under non-IID data, whereas existing hybrid methods are hyperparameter-heavy.
3. **Contribution and method:** Combines (1) FedProx proximal local updates, (2) error-feedback compensation $c_k^t = \Delta g_k^t + r_k^{t-1}$, (3) EMA-smoothed layer-wise magnitude threshold $\tau_k^t = \beta \tau_k^{t-1} + (1-\beta)\frac{1}{d}\sum|c_k^{t,i}|$ ($\beta=0.9$) keeping $I_k^t = \{i : |c_k^{t,i}| \ge \tau_k^t\}$, (4) **fixed Float16 quantization** of kept entries ($6|I_k^t|$ bytes = 4 B index + 2 B FP16), and (5) server-side momentum ($\mu=0.01$). Sketches $\mathcal{O}(1/\sqrt{T})$ non-convex rate (Sec. V).
4. **Evaluation design:** **3 clients** (full participation) on MNIST (MLP, 25 rounds), Fashion-MNIST (LeNet-5, 25 rounds), and CIFAR-10 (ResNet-18, 100 rounds); IID and Dirichlet $\alpha=0.5$. Baselines: FedAvg, FedPAQ, FP16 Quantization, Random 10% Sparse, Static Top-10% Sparse.
5. **Findings:** Table I (IID): Cuts upload bytes by **16×** on MNIST (96.3% vs FedAvg 90.5%), **5.5×** on FMNIST (91.2% vs 91.8%), and **10× (90%)** on CIFAR-10 (**64.85%** vs FedAvg 62.25%). Table II (Non-IID $\alpha=0.5$): CIFAR-10 **66.3%** (loss 1.51) vs FedAvg 54.46%, Static Top-10% 54.8%, Quantization 54.65%, FedPAQ 31.05%; FMNIST 87.26% (trails Quantization 90.64%).
6. **Limitations and reproducibility:** *Author-acknowledged:* Defers client-adaptive precision scheduling and full combined non-convex proof to future work (Sec. VII). *Assessment:* **Fixed FP16 precision** (6 B/coord, no adaptive $b_i \in \{2,4,8\}$ or bitmask coding); **no wireless rate, hard deadline $T_{\max}$, or energy budget $E_{\max}$**; tiny 3-client evaluation; internal inconsistency between Alg. 1 line 10 (zeros $r_k^t$ outside $I_k^t$) and Sec. V (standard EF $r_k^t = c_k^t - \tilde{u}_k^t$); bundles FedProx + server momentum without ablating them. No code link.
7. **Corpus relationships and project relevance:** **Primary modern hybrid baseline** for HeteroComp-FL; directly motivates testing whether joint adaptive $(k_i, b_i)$ under $(T_{\max}, E_{\max})$ outperforms fixed-FP16 adaptive thresholding.

---

### 2.2 Prior-Analysis & Bibliographic-Only Papers (`P001`–`P051`)

*(Depth strictly proportional to inspected notebook digests and cross-references.)*

#### <a id="p001"></a>P001 — EF21-P and Friends (`prp (1).pdf`)

1. **Citation & evidence:** Gruntkowska, K., Tyurin, A., & Richtárik, P. (2023). *ICML 2023*, PMLR 202. **Evidence:** Prior Analysis Digest.
2. **Problem & motivation:** Prior bidirectional compression bounds suffer multiplicative worker-server variance coupling ($\omega_s \omega_w$).
3. **Contribution & method:** Primal-space EF (`EF21-P`) for downlink contractive $\mathbb{B}(\alpha)$ paired with uplink unbiased DIANA/DCGD; decouples bidirectional noise to **additive** $\mathcal{O}((\frac{L}{\alpha\mu}+\frac{\omega}{n}\frac{L_{\max}}{\mu}+\omega)\log\frac{1}{\epsilon})$ (SC) and nonconvex Expected Smoothness rates.
4. **Evaluation & findings:** Logistic regression on `real-sim`, `w8a`, `CIFAR10`; 100×–1000× fewer downlink bits vs DIANA/EF21-BC/DASHA.
5. **Limitations & relevance:** No local steps, partial participation, or wireless deadlines; informs contractive $\mathbb{B}(\alpha)$ proof techniques and orthogonal downlink compression for **HeteroComp-FL**.

#### <a id="p002"></a>P002 — PyramidFL (`prp (3).pdf`)

1. **Citation & evidence:** Li, C., Zeng, X., Zhang, M., & Cao, Z. (2022). *ACM MobiCom 2022*. **Evidence:** Prior Analysis Digest.
2. **Problem & motivation:** Oort leaves fast selected clients idle while waiting for stragglers.
3. **Contribution & method:** Utility-based client selection + within-client ranking-based parameter dropout ($P_i \in [0.1, 0.6]$) and adaptive local iterations utilizing idle slack $T - t_i$.
4. **Evaluation & findings:** FedScale (OpenImage, Google Speech, StackOverflow, HARBox); 2.71×–13.66× speedup and +3.68%–7.33% accuracy vs Oort.
5. **Limitations & relevance:** Biased client selection, no quantization, no EF, no energy cap; contrasts with **HeteroComp-FL**'s uniform sampling + contractive $(k_i, b_i)$ compression.

#### <a id="p003"></a>P003 — UCI-HAR Dataset (`prp (4).pdf`)

1. **Citation & evidence:** Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). *ESANN 2013*. **Evidence:** Prior Analysis Digest.
2. **Specs & findings:** 30 subjects, 6 ADLs, 50 Hz accel+gyro, 2.56 s windows (128 samples, 50% overlap), 561 features; official 21/9 subject split; OVA SVM 96% acc (Sitting/Standing main confusion).
3. **Project relevance:** **Core Dataset #1** for HeteroComp-FL (Track A $N=21$ natural subjects).

#### <a id="p004"></a>P004 — WISDM v2.0 Dataset (`prp (5).pdf`)

1. **Citation & evidence:** Weiss, G. M., Yoneda, K., & Hayajneh, T. (2019). *IEEE Access*, 7. DOI: `10.1109/ACCESS.2019.2940729` (UCI ID 507, CC BY 4.0). **Evidence:** Prior Analysis Digest.
2. **Specs & findings:** 51 subjects, 18 activities, 20 Hz nominal (with Android timestamp jitter), phone + watch; RF personal HAR 89.7% (phone 6-ch), 88.8% (watch).
3. **Project relevance:** **Core Dataset #2** (WISDM-P smartphone-only); alerts to timestamp jitter and high difficulty of subject-disjoint 18-class HAR.

#### <a id="p005"></a>P005 — Edge-IIoTset Dataset (`prp (6).pdf`)

1. **Citation & evidence:** Ferrag, M. A., Friha, O., Hamouda, D., Maglaras, L., & Janicke, H. (2022). *IEEE Access*, 10. DOI: `10.1109/ACCESS.2022.3165809`. **Evidence:** Prior Analysis Digest.
2. **Specs & findings:** 20.95M records across 15 classes (14 attacks + Normal) from >10 IoT sensors; 61 protocol features after dropping 15 leaky ID/flow columns; centralized DNN 94.67% acc (minority F1 0.43–0.56); FedAvg 15-class non-IID 91.74% global acc (worst client 13.61%).
3. **Project relevance:** **Core Dataset #3**; justifies Macro-F1 metric and leakage-free session/device splitting.

#### <a id="p006"></a>P006 — Quantization in Federated Learning Survey (`prp (9).pdf`)

1. **Citation & evidence:** Ikram, Thakur, Guzzo, & Fortino (2026). *arXiv:2606.26822v1* (Jun 2026). **Evidence:** Prior Analysis Digest.
2. **Scope & findings:** PRISMA SLR of 60 peer-reviewed papers (2019–2026). Notes PTQ is preferred over QAT on energy-limited IoT devices and explicitly identifies open gaps in joint quantization+sparsification, client-specific adaptive precision, hardware/energy co-optimization, and standardized non-IID benchmarks. Catalogs `SQFL` (2024), `GRACE-FL` (2025), `BiPruneFL` (`P053`), `AdaGQ` (2023), `FedMPQ` (2024), `FedQNN` (2022).
3. **Project relevance:** Authoritative 2026 SLR validating **HeteroComp-FL**'s exact problem framing.

#### <a id="p007"></a>P007 — FL for Internet of Things Survey (`prp (10).pdf`)

1. **Citation & evidence:** Nguyen, D. C., Ding, M., Pathirana, P. N., Seneviratne, A., Li, J., & Poor, H. V. (2021). *IEEE COMST*. **Evidence:** Prior Analysis Digest.
2. **Scope & relevance:** Comprehensive FL-IoT survey covering healthcare/HAR, IIoT attack detection, and wireless resource/compression bottlenecks; intro citation for **HeteroComp-FL**.

#### <a id="p008"></a>P008 — FL: Challenges, Methods, and Future Directions (`prp (11).pdf`)

1. **Citation & evidence:** Li, T., Sahu, A. K., Talwalkar, A., & Smith, V. (2020). *IEEE Signal Processing Magazine* / arXiv:1908.07873. **Evidence:** Prior Analysis Digest.
2. **Key findings & relevance:** Warns that naive EF becomes stale under infrequent participation (validating HeteroComp-FL's $\rho_{\text{stale}}$ decay) and that ignoring dropouts biases models toward high-bandwidth devices.

#### <a id="p009"></a>P009 — Advances and Open Problems in Federated Learning (`prp (12).pdf`)

1. **Citation & evidence:** Kairouz, P., McMahan, H. B., et al. (2021). *Foundations and Trends in Machine Learning*, 14(1–2). **Evidence:** Prior Analysis Digest.
2. **Key findings & relevance:** Authoritative non-IID taxonomy, uplink-first compression priority, system-induced survival bias under straggler cutoffs, and stateful EF applicability in moderate-$N$ IoT fleets.

#### <a id="p010"></a>P010 — Flower: A Friendly Federated Learning Framework (`prp (19).pdf`)

1. **Citation & evidence:** Beutel, D. J., et al. (2022). *arXiv:2007.14390v5*. **Evidence:** Prior Analysis Digest.
2. **Key findings & relevance:** Framework-agnostic FL engine with raw byte-array serialization (<100 ms/round overhead), scaling to 15M clients and profiled on RPi/Jetson with HAR; core simulation engine for **HeteroComp-FL**.

#### <a id="p011"></a>P011 — FjORD (`prp (21).pdf`)

1. **Citation & evidence:** Horváth, S., et al. (2021). *NeurIPS 2021 Spotlight*. **Evidence:** Prior Analysis Digest.
2. **Method & findings:** Ordered Dropout nested width submodels ($p \in \{0.2\dots 1.0\}$) with self-distillation; beats eFD by 1.53–34.87 pp on CIFAR-10 and 1.57–6.27 pp on FEMNIST.
3. **Relevance:** Static-width model-heterogeneous contrast (no wireless/energy compression controller).

#### <a id="p012"></a>P012 — HeteroFL (`prp (22).pdf`)

1. **Citation & evidence:** Diao, E., Ding, J., & Tarokh, V. (2021). *ICLR 2021*. **Evidence:** Prior Analysis Digest.
2. **Method & findings:** Static upper-left submatrix width-shrinking with static BN (91.7% vs 81.0% GN on CIFAR-10 IID) and Masked Cross-Entropy.
3. **Relevance:** Model-heterogeneous FL baseline contrast; informs BN/GN normalization choices.

#### <a id="p013"></a>P013 — Power-of-Choice Client Selection (`prp (23).pdf`)

1. **Citation & evidence:** Cho, Y. J., Wang, J., & Joshi, G. (2022). *AISTATS 2022*. **Evidence:** Prior Analysis Digest.
2. **Method & findings:** Proves biased selection accelerates $\mathcal{O}(1/(T\bar{\rho}))$ convergence at the cost of non-vanishing solution bias $Q(\bar{\rho},\tilde{\rho})$ under non-IID $\Gamma>0$; up to 3× faster & +10% acc on FMNIST.
3. **Relevance:** Justifies **HeteroComp-FL**'s uniform client sampling without replacement to avoid selection bias.

#### <a id="p014"></a>P014 — TimelyFL (`prp (24).pdf`)

1. **Citation & evidence:** Zhang, T., et al. (2023). *CVPR 2023 FedVision Workshop*. **Evidence:** Prior Analysis Digest.
2. **Method & findings:** Buffered AsyncFL with adaptive time interval $T_k$ and partial layer freezing; 1.28×–2.89× speedup and +3.27–6.25 pp acc vs FedBuff on CIFAR-10/Speech/Reddit.
3. **Relevance:** Async partial-training contrast vs. synchronous full-model compression.

#### <a id="p015"></a>P015 — FedBalancer (`prp (26).pdf`)

1. **Citation & evidence:** Shin, J., Li, Y., Liu, Y., & Lee, S.-J. (2022). *ACM MobiSys 2022*. **Evidence:** Prior Analysis Digest.
2. **Method & findings:** Loss-threshold sample selection + adaptive deadline control; 1.34× speedup & +3.3% acc on 21-Android Flower/UCI-HAR testbed. **Key finding:** On real Wi-Fi, comm latency spikes up to **3.91×** mean while compute is nearly constant.
3. **Relevance:** Empirical validation on UCI-HAR that wireless uplink variance dominates round deadlines.

#### <a id="p016"></a>P016 — Oort (`prp (29).pdf`)

1. **Citation & evidence:** Lai, F., et al. (2021). *USENIX OSDI 2021*. **Evidence:** Prior Analysis Digest.
2. **Method & findings:** UCB-style statistical+system utility client selector with pacer; 1.2×–14.1× speedup and +1.3–9.8% acc vs random selection.
3. **Relevance:** Orthogonal guided client-selection baseline.

#### <a id="p017"></a>P017 — Better Theory for SGD in the Nonconvex World (`prp (31).pdf`)

1. **Citation & evidence:** Khaled, A., & Richtárik, P. (2020). *arXiv:2002.03329v3*. **Evidence:** Prior Analysis Digest.
2. **Contribution & relevance:** Introduces Expected Smoothness (strictly weaker than BV/RG), proving $\mathcal{O}(\epsilon^{-4})$ nonconvex and $\mathcal{O}(\epsilon^{-1})$ PL rates under subsampling + unbiased $\omega$-compression; foundational theory reference.

#### <a id="p018"></a>P018 — On the Convergence of FedAvg on Non-IID Data (`prp (32).pdf`)

1. **Citation & evidence:** Li, X., Huang, K., Yang, W., Wang, S., & Zhang, Z. (2020). *ICLR 2020*. **Evidence:** Prior Analysis Digest.
2. **Contribution & relevance:** Proves $\mathcal{O}(1/T)$ strongly convex non-IID FedAvg convergence, necessity of LR decay for $E>1$, and instability of naive Scheme II averaging on unbalanced data.

#### <a id="p019"></a>P019 — Federated Learning with Non-IID Data (`prp (33).pdf`)

1. **Citation & evidence:** Zhao, Y., et al. (2018). *arXiv:1806.00582v2*. **Evidence:** Prior Analysis Digest.
2. **Findings & relevance:** Documents up to 51.31% CIFAR-10 / 54.5% KWS accuracy drop under 1-class non-IID FedAvg and links weight divergence to Earth Mover's Distance (EMD).

#### <a id="p020"></a>P020 — Measuring Non-IID Effects & FedAvgM (`prp (34).pdf`)

1. **Citation & evidence:** Hsu, T.-M. H., Qi, H., & Brown, M. (2019). *NeurIPS 2019 FL Workshop*. **Evidence:** Prior Analysis Digest.
2. **Findings & relevance:** Establishes Dirichlet $\text{Dir}(\alpha)$ non-IID protocol and server-side Nesterov momentum (`FedAvgM`, boosting extreme non-IID CIFAR-10 from 30.1% to 76.9%).

#### <a id="p021"></a>P021 — FedAvg (`prp (42).pdf`)

1. **Citation & evidence:** McMahan, H. B., et al. (2017). *AISTATS 2017*. **Evidence:** Prior Analysis Digest.
2. **Contribution & relevance:** Foundational FL algorithm (10×–100× fewer rounds than FedSGD); primary uncompressed baseline defining target scores $\tau_{d,\alpha}$.

#### <a id="p022"></a>P022 — Adaptive FL with Gradient Compression in Uplink NOMA (`prp (43).pdf`)

1. **Citation & evidence:** Sun, H., Ma, X., & Hu, R. Q. (2020). *arXiv:2003.01344v1*. **Evidence:** Prior Analysis Digest.
2. **Method & findings:** Uplink NOMA + channel-adaptive DoReFa quantization *or* Top-$r$ sparsification + Golomb coding + EF within 0.5 s slot; $\ge 7\times$ latency reduction vs TDMA-FedAvg; sparsification beats quantization at low bit budgets.
3. **Limitations & relevance:** Selects *either* sparsity *or* quantization (not joint $(k_i, b_i)$), no convergence proof, no energy cap.

#### <a id="p023"></a>P023 — EAFO (`prp (44).pdf`)

1. **Citation & evidence:** Chen, et al. (2022). *arXiv:2206.11448v1*. **Evidence:** Prior Analysis Digest.
2. **Method & relevance:** Globally adapts local steps $I_t$ (decreasing) and unbiased atomic sparsity $\epsilon_t$ (increasing); uniform across all clients, full participation, no EF or per-client deadlines/energy caps.

#### <a id="p024"></a>P024 — Wireless FL: Digital vs. Analog (`prp (45).pdf`)

1. **Citation & evidence:** Yao, et al. (2024). *IEEE ICC 2024* / arXiv:2405.17759v1. **Evidence:** Prior Analysis Digest.
2. **Findings & relevance:** Proves digital quantized uplinks are more power-efficient ($\mathcal{O}(\exp(\epsilon/P))$ vs $\mathcal{O}(1/P)$) and CSI-robust than analog AirComp under peak power and moderate $K$; U-shaped error in bit-width $b$.

#### <a id="p025"></a>P025 — FL over Energy Harvesting Wireless Networks (`prp (49).pdf`)

1. **Citation & evidence:** Hamdi, et al. (2021). *IEEE GLOBECOM 2021*. **Evidence:** Prior Analysis Digest.
2. **Method & relevance:** Massive MIMO EH scheduling (`USEM`) boosting scheduled users 50%–100% on binary MNIST; uncompressed updates.

#### <a id="p026"></a>P026 — Energy-Efficient FEEL (`prp (52).pdf`)

1. **Citation & evidence:** Mo, X., & Xu, J. (2020). *arXiv:2003.00199v1*. **Evidence:** Prior Analysis Digest.
2. **Method & relevance:** Joint DVFS CPU frequency + NOMA/TDMA TX energy minimization under total delay cap $T$ with fixed 12-bit quantization ($K=3$ MNIST); grounded wireless+CPU energy model.

#### <a id="p027"></a>P027 — Cost-Effective FL Design (`prp (53).pdf`)

1. **Citation & evidence:** Luo, B., et al. (2021). *IEEE INFOCOM 2021*. **Evidence:** Prior Analysis Digest.
2. **Findings & relevance:** Biconvex $(K, E)$ time-energy optimization validated on 20 Raspberry Pi 4s; confirms $K=20/N=100$ as the time-energy sweet spot.

#### <a id="p028"></a>P028 — FL via Over-the-Air Computation (`prp (55).pdf`)

1. **Citation & evidence:** Yang, K., Jiang, T., Shi, Y., & Ding, Z. (2020). *IEEE TWC 2020*. **Evidence:** Prior Analysis Digest.
2. **Method & relevance:** Canonical MIMO AirComp DC-programming device selection; requires multi-antenna BS and analog symbol sync unavailable on COTS IoT radios.

#### <a id="p029"></a>P029 — ML at the Wireless Edge: D-DSGD vs A-DSGD (`prp (57).pdf`)

1. **Citation & evidence:** Amiri, M. M., & Gündüz, D. (2020). *IEEE TSP 2020*. **Evidence:** Prior Analysis Digest.
2. **Findings & relevance:** Shows error-compensated sparse+quantized digital transmission (`D-DSGD`) strongly beats SignSGD/QSGD on non-IID MNIST, and sparser updates over more rounds beat denser updates at equal symbols.

#### <a id="p030"></a>P030 — FL over Wireless Fading Channels (`prp (58).pdf`)

1. **Citation & evidence:** Amiri, M. M., & Gündüz, D. (2020). *IEEE TWC 2020*. **Evidence:** Prior Analysis Digest.
2. **Findings & relevance:** Extends `P029` to OFDM Rayleigh fading; shows error accumulation rescues channel-dropped entries (`ECESA` > `ESA`).

#### <a id="p031"></a>P031 — CoCoFL (`prp (67).pdf`)

1. **Citation & evidence:** Pfeiffer, K., Rapp, M., Khalili, R., & Henkel, J. (2023). *TMLR 06/2023*. **Evidence:** Prior Analysis Digest.
2. **Method & findings:** Partial NN block freezing + int8 frozen-block quantization; beats HeteroFL/FjORD by up to +20 pp on resource-correlated non-IID (`rc-non-iid@0.1`, 72.4% vs 53.0% on MobileNet CIFAR-10) with strong/weak group parity.
3. **Relevance:** Proves keeping weak Tier-1 IoT clients active is critical for fairness; explicitly notes update compression is orthogonal.

#### <a id="p032"></a>P032 — FedDST (`prp (69).pdf`)

1. **Citation & evidence:** Bibikar, S., Vikalo, H., Wang, Z., & Chen, X. (2022). *AAAI 2022*. **Evidence:** Prior Analysis Digest.
2. **Method & findings:** RigL-style dynamic sparse training at fixed sparsity $S$; hits 50.67% vs FedAvgM 40.52% on 2-class CIFAR-10 at 16 GiB upload cap.
3. **Relevance:** Uniform FP32 structural sparsity without quantization or wireless deadline/energy adaptation.

#### <a id="p033"></a>P033 — FedPM (`prp (71).pdf`)

1. **Citation & evidence:** Isik, B., Pase, F., Gündüz, D., Weissman, T., & Zorzi, M. (2023). *ICLR 2023*. **Evidence:** Prior Analysis Digest.
2. **Method & findings:** Trains Bernoulli probability masks over frozen random weights with `BayesAgg`; beats SignSGD/QSGD/DRIVE/EDEN at 0.8–0.99 bpp.
3. **Relevance:** Cannot dynamically compress below \~0.8 bpp for tight deadlines and requires overparameterized models.

#### <a id="p034"></a>P034 — EDEN (`prp (73).pdf`)

1. **Citation & evidence:** Vargaftik, S., et al. (2022). *ICML 2022*. **Evidence:** Prior Analysis Digest.
2. **Method & findings:** Stateless unbiased DME via Randomized Hadamard Transform + Lloyd-Max quantization supporting arbitrary heterogeneous client bit budgets $b>0$ and packet drops; sole scheme converging on CIFAR-100 at $b=0.5$.
3. **Relevance:** Premier unbiased heterogeneous-bitrate DME reference; lacks magnitude-aware Top-$k$ + EF and wireless $(T_{\max}, E_{\max})$ solver.

#### <a id="p035"></a>P035 — DRIVE (`prp (74).pdf`)

1. **Citation & evidence:** Vargaftik, S., et al. (2021). *NeurIPS 2021*. **Evidence:** Prior Analysis Digest.
2. **Method & relevance:** 1-bit rotated DME ($\text{vNMSE}\to \pi/2-1$); fixed \~1 bpp without adaptive $(k_i, b_i)$.

#### <a id="p036"></a>P036 — Structured and Sketched Updates (`prp (77).pdf`)

1. **Citation & evidence:** Konečný, J., et al. (2017). *NIPS 2016 Workshop* / arXiv:1610.05492v2. **Evidence:** Prior Analysis Digest.
2. **Findings & relevance:** Foundational structured-vs-sketched FL compression taxonomy; 256× savings on CIFAR-10 with subsampling + 2-bit + Hadamard.

#### <a id="p037"></a>P037 — Gradient Dropping (`prp (80).pdf`)

1. **Citation & evidence:** Aji, A. F., & Heafield, K. (2017). *EMNLP 2017*. **Evidence:** Prior Analysis Digest.
2. **Findings & relevance:** Seminal 99% Top-$k$ + EF; empirically proves **2-bit quantization succeeds where 1-bit stalls** after Top-1% sparsification (supporting HeteroComp-FL's $b_{\min}=2$).

#### <a id="p038"></a>P038 — FedDQ (`prp (87).pdf`)

1. **Citation & evidence:** Qu, L., Song, S., & Tsui, C.-Y. (2022). *IEEE GLOBECOM 2022*, pp. 281–286. **Evidence:** Bibliographic / Cross-Reference Only (cited in `P055` FedAQ).
2. **Summary & relevance:** Uplink-only descending quantization conference predecessor to `P055` (FedAQ).

#### <a id="p039"></a>P039 — FedCOM & FedCOMGATE (`prp (91).pdf`)

1. **Citation & evidence:** Haddadpour, F., Kamani, M. M., Mokhtari, A., & Mahdavi, M. (2021). *AISTATS 2021*. **Evidence:** Prior Analysis Digest.
2. **Method & findings:** Unifies periodic local SGD + unbiased uplink compression + local gradient tracking (`FedCOMGATE`); matches SCAFFOLD at \~8× fewer uplink bits.
3. **Relevance:** Uniform static quantization without per-client $(k_i, b_i)$ or wireless deadlines.

#### <a id="p040"></a>P040 — Sparse Ternary Compression (`prp (93).pdf`)

1. **Citation & evidence:** Sattler, F., Wiedemann, S., Müller, K.-R., & Samek, W. (2020). *IEEE TNNLS 2020*. **Evidence:** Prior Analysis Digest.
2. **Method & findings:** Bidirectional Top-$p\%$ + ternarization + client/server EF + Golomb coding; 199.5× upload byte savings on CIFAR-10 and strong 1-class non-IID resilience; shows momentum harms under small-batch non-IID.
3. **Relevance:** Seminal joint sparse+quant+EF benchmark; fixed uniform $p$ and 1-bit ternary precision.

#### <a id="p041"></a>P041 — MARINA (`prp (96).pdf`)

1. **Citation & evidence:** Gorbunov, E., Burlachenko, K. P., Li, Z., & Richtárik, P. (2021). *ICML 2021*. **Evidence:** Bibliographic / Cross-Reference Only (cited in `P039` and `P057`).
2. **Summary & relevance:** Variance-reduced non-convex compressed distributed learning; noted in `P039` digest for critiquing Assumption 5 of FedCOMGATE.

#### <a id="p042"></a>P042 — Error Feedback Fixes SignSGD (`prp (98).pdf`; Exact Duplicate: `prp (100).pdf`)

1. **Citation & evidence:** Karimireddy, S. P., Rebjock, Q., Stich, S. U., & Jaggi, M. (2019). *ICML 2019* / arXiv:1901.09847v2. **Evidence:** Bibliographic / Cross-Reference + Duplicate Log (`prp (100)`).
2. **Summary & relevance:** Foundational proof that error feedback restores convergence for biased contractive compressors (including SignSGD and Top-$k$).

#### <a id="p043"></a>P043 — Sparsified SGD with Memory (`prp (101).pdf`)

1. **Citation & evidence:** Stich, S. U., Cordonnier, J.-B., & Jaggi, M. (2018). *NeurIPS 2018*. **Evidence:** Prior Analysis Digest.
2. **Contribution & findings:** Formalizes $k$-contractive operators and proves $\mathcal{O}(G^2/(\mu T))$ strongly convex convergence for MEM-SGD; 1–2 orders of magnitude fewer bits than QSGD on `epsilon`/`RCV1`.
3. **Relevance:** Origin of contractive operator definition and perturbed-iterate EF analysis.

#### <a id="p044"></a>P044 — Deep Gradient Compression (`prp (102).pdf`)

1. **Citation & evidence:** Lin, Y., Han, S., Mao, H., Wang, Y., & Dally, W. J. (2018). *ICLR 2018*. **Evidence:** Prior Analysis Digest.
2. **Method & findings:** Top-$k$ + residual EF + momentum correction + gradient clipping + warm-up; 270×–600× lossless gradient compression across vision/NLP/speech.
3. **Relevance:** Datacenter-focused static sparsification; informs warm-up and clipping practices.

#### <a id="p045"></a>P045 — QSGD (`prp (103).pdf`)

1. **Citation & evidence:** Alistarh, D., Grubic, D., Li, J., Tomioka, R., & Vojnovic, M. (2017). *NIPS 2017*. **Evidence:** Prior Analysis Digest.
2. **Method & findings:** Unbiased minimal-variance $s$-level stochastic quantization + Elias coding; 1.8×–2.7× multi-GPU speedups.
3. **Relevance:** Canonical static quantization baseline for HeteroComp-FL.

#### <a id="p046"></a>P046 — Energy-Efficient Quantized FL for Resource-Constrained IoT (`prp (104).pdf`)

1. **Citation & evidence:** Compaoré, et al. (2025). *arXiv* (Sep 2025). **Evidence:** Prior Analysis Digest.
2. **Method & findings:** Finite-blocklength wireless transmission + fixed-point stochastic QNN + CMA-ES global $(n, P_{tx}, q)$ optimization; cuts MNIST energy by 75.31% with FP8 (coarser FP4 increases total rounds and energy).
3. **Relevance:** Wireless energy-aware quantization; global CMA-ES without per-client $(k_i, b_i)$ or sparsification.

#### <a id="p047"></a>P047 — FLARE (`prp (105).pdf`; Exact Duplicate: `prp (107).pdf`)

1. **Citation & evidence:** Greidi, & Cohen (2024). *arXiv:2312.13795v2* (Jul 2024). **Evidence:** Prior Analysis Digest.
2. **Method & findings:** Mitigates EF staleness under 99.999% Top-$K$ sparsity via masked proximal-pulling regularizer; tightens sparsity scaling from $1/\delta \to 1/\sqrt{\delta}$ (convex) and $1/\delta^2 \to 1/\delta$ (non-convex).
3. **Relevance:** Directly addresses EF staleness under extreme sparsity; FP32 sparsification-only.

#### <a id="p048"></a>P048 — GradESTC (`prp (106).pdf`)

1. **Citation & evidence:** Zheng, et al. (2026). *IEEE Trans. Computers* / arXiv (Jan 2026). **Evidence:** Prior Analysis Digest.
2. **Method & findings:** Client-specific orthonormal SVD bases with incremental error-subspace replacement; cuts uplink overhead by 39.79% avg over strongest baseline (86.70% vs FedAvg on CIFAR-10 IID).
3. **Relevance:** Low-rank SVD compression; heavy local SVD compute for MCU-tier IoT devices.

#### <a id="p049"></a>P049 — Joint Sparsification and Quantization for Heterogeneous Devices in Energy Constrained FL (`prp (108).pdf`)

1. **Citation & evidence:** Wang, Chen, Deng, & Gui (2024). *IEEE/CIC ICCC 2024*, pp. 879–884. **Evidence:** Prior Analysis Digest.
2. **Method & findings:** Jointly optimizes CPU frequency, TDMA uplink time, per-user unbiased Rand-$k$ sparsity $\delta_n$, and a **uniform bit-width $b$ across all users** via Lagrange dual + Lambert $\mathcal{W}_0$ + Newton + exhaustive $b\in[1,32]$ search under energy and compression-variance caps on IID MNIST (10 users); beats quantization-only and sparsification-only in convergence time.
3. **Limitations & relevance:** **Strongest joint-compression counterexample**—yet forces identical $b$ across all clients, uses unbiased Rand-$k$ *without* EF, requires centralized server TDMA/DVFS control knowing global $\|\Delta w_n\|_2^2$ and CSI, has no hard per-round deadline $T_{\max}$, and tests IID MNIST only.

#### <a id="p050"></a>P050 — TEASQ-Fed (`prp (109).pdf`)

1. **Citation & evidence:** Jia, et al. (2023). *arXiv* (Dec 2023). **Evidence:** Prior Analysis Digest.
2. **Method & findings:** Proactive async FL + FedProx + bidirectional Top-$p_s\%$ + QSGD with offline pre-trained search and dynamic decay; +10.08% over TEA-Fed at 100 s non-IID Fashion-MNIST, but lower final accuracy due to lack of EF.
3. **Relevance:** Confirms omitting EF degrades final accuracy under joint sparse+quant compression.

#### <a id="p051"></a>P051 — Frequency-Domain Quantization and Client-Side Network-Aware Scheme Selection (`prp (110).pdf`)

1. **Citation & evidence:** Ahmed, & Jamal (2026). *IEEE Access*, 14, 60616–60628 (Apr 2026). **Evidence:** Prior Analysis Digest.
2. **Method & findings:** Double-DCT quantizers (`FCQ`, `LFP-DDCT`) + client-side percentile selector switching among LP/QSGD/LFP-DDCT from bandwidth/congestion score; 0.938 vs 0.943 on FEMNIST and 0.811 vs 0.814 on CIFAR-10 (10 rounds only).
3. **Relevance:** Client-side network-aware quantization; no sparsification, no EF, no energy/deadline optimization, heavy double-DCT compute.

### 2.3 Missing-Evidence Ledger (57 Unresolved Records in Current Retrieval Window)

The following **57 records** belong to the 122-PDF corpus (Batches 1–10) but were not surfaced in the retrieval context for this review. Per strict verification rules, their titles, methods, and results are **not invented** and are marked **Unresolved (Not Surfaced in Current Context)**:

* **Batch 01 (3):** `prp (2)`, `prp (7)`, `prp (8)`
* **Batch 02 (7):** `prp (13)`, `prp (14)`, `prp (15)`, `prp (16)`, `prp (17)`, `prp (18)`, `prp (20)`
* **Batch 03 (4):** `prp (25)`, `prp (27)`, `prp (28)`, `prp (30)`
* **Batch 04 (6):** `prp (35)`, `prp (36)`, `prp (37)`, `prp (38)`, `prp (39)`, `prp (40)`
* **Batch 05 (5):** `prp (41)`, `prp (46)`, `prp (47)`, `prp (48)`, `prp (50)`
* **Batch 06 (3):** `prp (51)`, `prp (54)`, `prp (56)`
* **Batch 07 (8):** `prp (59)`, `prp (60)`, `prp (61)`, `prp (62)`, `prp (63)`, `prp (64)`, `prp (65)`, `prp (66)`
* **Batch 08 (5):** `prp (68)`, `prp (70)`, `prp (72)`, `prp (75)`, `prp (76)`
* **Batch 09 (10):** `prp (78)`, `prp (79)`, `prp (81)`, `prp (82)`, `prp (83)`, `prp (84)`, `prp (85)`, `prp (86)`, `prp (88)`, `prp (89)`
* **Batch 10 (6):** `prp (90)`, `prp (92)`, `prp (94)`, `prp (95)`, `prp (97)`, `prp (99)`

*(Total unresolved = 3+7+4+6+5+3+8+5+10+6 = **57 records**.)*

---

## 3. Cross-Paper Literature Synthesis

1. **Joint Sparsification + Quantization + Error Feedback:** Foundational works (`P040` STC, `P037` Gradient Dropping, `P043` MEM-SGD, `P042` EF-SignSGD) and recent hybrids (`P053` BiPruneFL, `P060` ANC, `P063` FedSparQ) independently confirm that combining sparsification, low-bit quantization, and local error feedback yields 10×–1000× compression while preserving non-IID convergence. Conversely, omitting error feedback in joint compression (`P050` TEASQ-Fed, `P061` FedAdaptQ) causes final-accuracy degradation or relies on weak baselines. `P037` empirically establishes that **2-bit quantization** succeeds where 1-bit stalls after aggressive Top-$k$ sparsification.
2. **Adaptive Precision & Sparsity — Apparent Contradictions Resolved:**
   * *Increasing vs. Decreasing Uplink Precision:* `AdaQuantFL` (cited in `P052`, `P055`) increases uplink bits over rounds, whereas `P055` (`FedAQ`) proves under Cauchy-Schwarz energy optimization that optimal uplink bits **decrease** with shrinking update range $R_m^i(\Delta w)$ while downlink bits **increase** with growing weight range $R_m(w)$, saving up to 66.7% energy.
   * *Server Momentum under Non-IID:* `P020` (`FedAvgM`) and `P063` (`FedSparQ`) show server momentum stabilizes non-IID convergence, whereas `P040` (`STC`) shows momentum harms convergence when batch sizes are tiny ($b<20$) under extreme 1-class non-IID and low participation.
   * *Digital vs. Analog Wireless FL:* `P029`/`P030` show analog AirComp (`A-DSGD`/`CA-DSGD`) beats digital schemes under tight bandwidth, while `P024` proves digital quantized uplinks are more power-efficient under peak power budgets and far more robust to imperfect CSI—validating digital compression for COTS IoT radios.
3. **System-Induced Bias & Hard Deadlines:** `P008`, `P009`, `P013`, and `P031` (`CoCoFL`) establish that dropping slow/low-bandwidth clients or using biased selection introduces non-vanishing solution bias and destroys per-tier fairness on resource-correlated non-IID data. `P015` (`FedBalancer`) proves on real Wi-Fi/UCI-HAR hardware that uplink latency spikes up to 3.91× mean while compute is stable.
4. **Evidence Weaknesses Across the Corpus:**
   * *Tiny or IID-only evaluations:* `P063` (`FedSparQ`: 3 clients), `P058` (`AdapComFL`: 7 clients), `P049` (10 IID MNIST clients), `P055` (`FedAQ`: 4–10 IID clients), `P060` (`ANC`: 15 IID clients), `P054` (`FL-CATE`: 5–25 IID clients).
   * *Missing compression baselines or unablated add-ons:* `P061` (`FedAdaptQ`) compares only against FedAvg; `P063` (`FedSparQ`) bundles FedProx + server momentum without isolating compression; `P051` runs only 10 rounds.
   * *Server-side solver bottleneck:* `P049`, `P052`, `P059`, and `P060` rely on centralized server-side resource/knapsack/Hungarian/MINLP solvers requiring global CSI or metadata before upload.

---

## 4. Deduplicated Master SOTA Comparison Matrix

### 4A. Method Index

| Method ID | Canonical Method | Aliases | Paper IDs | Core Mechanism | Key Assumptions | Heterogeneity Supported | Joint vs. Separate | Closest Overlap w/ HeteroComp-FL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M001` | FedAvg | Local SGD | `P021`, `P018` | Periodic local SGD + weighted avg | Full precision | Statistical (limited) | Separate | Uncompressed reference baseline |
| `M002` | FedAvgM | Server Momentum | `P020` | FedAvg + server Nesterov momentum | Full precision | Non-IID (Dirichlet) | Separate | Server stabilization |
| `M003` | QSGD | — | `P045`, `P052`, `P057` | Unbiased $s$-level stochastic quant + Elias | Static bit-width | None | Separate | Static quantization baseline |
| `M004` | DGC / Gradient Dropping | Top-$k$ + EF | `P037`, `P043`, `P044` | Top-$k$ sparsification + residual EF | Static $k$, FP32 | None | Separate | Static Top-$k$ + EF baseline |
| `M005` | STC | Sparse Ternary Comp. | `P040` | Bidir Top-$p\%$ + ternarization + EF + Golomb | Static $p$, 1-bit ternary | Non-IID, partial part. | Joint (static) | Joint sparse+quant+EF+wire coding |
| `M006` | FedCOM / FedCOMGATE | — | `P039` | Periodic SGD + unbiased quant + grad tracking | Static quant | Non-IID (`FedCOMGATE`) | Separate | Compressed local-SGD theory |
| `M007` | EDEN / DRIVE | — | `P034`, `P035` | Hadamard rotation + Lloyd-Max unbiased DME | Stateless, no EF | Het. client bitrates, drops | Separate | Het. bitrates without $(T_{\max},E_{\max})$ |
| `M008` | FedPM / KLMS | FedPM-KLMS | `P033`, `P057` | Random-net masks + side-info importance samp. | Overparam. nets | Non-IID, partial part. | Separate | Sub-1-bpp adaptive coding |
| `M009` | CoCoFL | — | `P031` | Partial NN freezing + int8 frozen blocks | Hardware LUTs | Compute, RAM, UL, rc-non-IID | Joint (sys+data) | Tier-1 fairness; orthogonal to comp. |
| `M010` | FedDST | — | `P032` | Dynamic sparse training (RigL) in FL | Static sparsity $S$, FP32 | Non-IID | Separate | Bytes-capped sparse FL |
| `M011` | LAQ-HC | — | `P052` | Tanh loss-impact curve + server GKP bit alloc | Server GKP, no EF | Bandwidth, data quality | Separate (quant only) | Adaptive per-client $b_i$ under BW cap |
| `M012` | BiPruneFL | — | `P053` | Frozen binary weights + Biprop + STC/BMC | Static $p, sp$; large nets | Non-IID, partial part. | Joint (static) | Binary compute + sparse/quant comm |
| `M013` | FL-CATE | — | `P054` | Online norm/cost ratio Top-$B$ + EF | FP32, full part., IID | Packet/energy/latency cost | Separate (sparse only) | Client-local cost-adaptive sparse+EF |
| `M014` | FedAQ / FedDQ | — | `P055`, `P038` | Range-driven UL descending / DL ascending quant | Full part., IID, no EF | None (homogeneous) | Separate (quant only) | Energy-constrained adaptive $b$ |
| `M015` | FedHQ | — | `P056` | Geometric PTQ/QAT init + few-round refine | Fixed INT8 comm | Compute, RAM, Non-IID | Separate (local train) | Hybrid PTQ/QAT compute allocation |
| `M016` | AdapComFL | — | `P058` | LSTM BW pred + elastic-row Count-Sketch | No EF, no energy cap | Dynamic client BW | Separate (sketch only) | Client-local BW-adaptive compression |
| `M017` | FedRIC / FedRICE | — | `P059` | O-RAN UA/CBA + desc. quant AGD + hier. agg | O-RAN hierarchy, no EF | UE compute, slices, fading | Joint (server-side) | Hard deadline $T_{\max}$ in wireless FL |
| `M018` | ANC | — | `P060` | Server OFDMA RB/power + $n$-ary + 10% Top-$k$ + EF | Server CSI, fixed $\rho$, IID | Wireless fading, PER | Joint (server-side) | Energy/delay-constrained sparse+quant |
| `M019` | Wang et al. ICCC 2024 | — | `P049` | Server TDMA/DVFS + Rand-$k$ $\delta_n$ + uniform $b$ | Server solver, no EF, IID | Compute, channel, energy | Joint (uniform $b$) | Closest joint $(\delta_n, b)$ energy opt. |
| `M020` | FedAdaptQ | — | `P061` | Heuristic var/loss Top-$K$ + 8/4-bit layer quant | No EF, no deadline/energy | Non-IID (UCI-HAR) | Joint (heuristic) | Closest UCI-HAR sparse+quant baseline |
| `M021` | adaMC / adaMC-FL | — | `P062` | Parallel $L_1$-FTRL aux nets + bias correction | FP32, full part., +2 MB | Non-IID (4-class) | Separate (sparse only) | Direct IEEE IoT-J 2025 baseline |
| `M022` | FedSparQ | — | `P063` | FedProx + EMA threshold + FP16 + EF + mom. | Fixed FP16, no deadline | Non-IID ($\alpha=0.5$) | Joint (fixed FP16) | Direct modern sparse+quant+EF baseline |
| `M023` | **HeteroComp-FL** | — | Project Spec v3.0 | Client-local exact-distortion $(k_i,b_i)$ + EF | Hard $(T_{\max}, E_{\max})$ | Compute, BW, Energy, Non-IID | **Joint (client-local)** | **Target System (Pre-Execution)** |

### 4B. Results Matrix (Selected Primary Comparable Benchmarks)

*All results below are **Author-Reported** unless noted. Rankings are left **Open** across rows with differing client counts, non-IID skew, or budgets.*

| Result ID | Method ID | Source Paper | Locator | Dataset & Split | Model | Clients ($N / K$) | Heterogeneity | Budget (Rounds / Cap) | Metric (Dir.) | Reported Result | Runs / Uncert. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `R001` | `M011` | `P052` | Table II, p.4422 | CIFAR-100 (Dir=1) | ResNet-152 | 20 / GKP | BW $\sigma_B^2=20$, 80% cap | To conv. | Runtime (↓) | **1917.70 s** (1.66× vs QSGD) | Not reported |
| `R002` | `M011` | `P052` | Table II, p.4422 | CIFAR-100 (Dir=1) | ResNet-152 | 20 / GKP | BW $\sigma_B^2=100$, 80% cap | To conv. | Runtime (↓) | **4908.85 s** (2.24× vs QSGD) | Not reported |
| `R003` | `M012` | `P053` | Table 3, p.42452 | CIFAR-10 (2-cls NIID) | ResNet-9 | 500 / 10 | 2-cls non-IID | Fixed iters | Acc (↑) / UL (↓) | **83.41%** / 44.7 Gb (88.1× vs FedAvg) | 3 runs |
| `R004` | `M012` | `P053` | Table 3, p.42452 | CIFAR-100 (2-cls NIID) | ResNet-18 | 500 / 10 | 2-cls non-IID | Fixed iters | Acc (↑) / UL (↓) | **60.11%** / 109.8 Gb (87.9× vs FedAvg) | 3 runs |
| `R005` | `M013` | `P054` | Sec VII-B/C/D | MNIST (IID) | MLP | 5 / 5 | 802.15.4 packet | To 85% acc | Bits / Eng / Time (↓) | **-87.5% / -89% / -89.5%** vs FedAvg | 5 runs |
| `R006` | `M014` | `P055` | Table II, p.16 | CIFAR-10 (IID) | ResNet-18 | 4 / 4 | Homogeneous | To 86.0% acc | Joint UL+DL Eng (↓) | **3.1 mJ** (-66.7% vs Fixed 8-bit 9.3 mJ) | Not reported |
| `R007` | `M015` | `P056` | Table I, p.4 | CIFAR-100 (Dir=0.5) | ResNet-18 | 10 / 10 | Compute/RAM + NIID | 50 rounds | Acc (↑) / Speed (↑) | **46.35%** / **2.47×** vs FedAQT | Not reported |
| `R008` | `M008` | `P057` | Table 2, p.9 | CIFAR-100 ($c_{\max}=40$) | ResNet-18 | 100 / 20 | Non-IID | 200 rounds | Acc (↑) / Bitrate (↓) | **48.0%** / **0.012 bpp** (2650× comp) | 3 runs ($\pm 0.001$) |
| `R009` | `M016` | `P058` | Fig. 6, p.7 | FEMNIST (NIID) | ResNet-56 | 7 / 7 | Real 7-node dyn BW | 400 rounds | UL Time (↓) | **\~0.5 s** ($cr\approx 0.36$) vs 3.2 s FedAvg | Not reported |
| `R010` | `M017` | `P059` | Fig. 3b, p.5 | ColO-RAN | LSTM-64 | 50 / UA | UE comp, slices, fading | Hard 1 s DDL | Acc (↑) / Time (↓) | **96.76%** / **0.81 s** (vs FedAvg 81.5%/2.75 s) | Not reported |
| `R011` | `M017` | `P059` | Fig. 4c, p.5 | Telecom Italia | LSTM-64 | 100 / UA | Rayleigh fading | 60 rounds | Volume (↓) | **1000 Mbits** (`FedRICE` 500 vs FedAvg 5200) | Not reported |
| `R012` | `M018` | `P060` | Figs. 5–7, p.10849 | MNIST (IID) | LeNet-5 CNN | 15 / 10 RBs | Rayleigh, PER, 0.5 s/0.03 J | 200 rounds | Acc (↑) | **\~90.8%** at \~150 Mbit (vs UVeQFed \~87%) | Multi-run avg |
| `R013` | `M020` | `P061` | Sec IV, p.4–5 | **UCI-HAR** (Dir=0.5) | CNN | 30 / 15 | Non-IID | 50 rounds | Acc (↑) / Comm (↓) | **92.17%** / **306.29 s** (vs FedAvg 91.38%/474.65 s) | Not reported |
| `R014` | `M021` | `P062` | Table IV–V, p.26167 | CIFAR-10 (IID) | MedCNN / VGG11 | 5 / 5 | Homogeneous | 100 rounds | Acc (↑) / Nonzero (↓) | **77.25% (16.43%)** / **80.16% (10.39%)** | Not reported |
| `R015` | `M022` | `P063` | Table II, p.8 | CIFAR-10 (Dir=0.5) | ResNet-18 | 3 / 3 | Non-IID | 100 rounds | Acc (↑) / Bytes (↓) | **66.3%** (vs FedAvg 54.46%) / -90% bytes (IID) | Not reported |
| `R016` | `M005` | `P040` | Sec V | CIFAR-10 (IID / 1-cls) | VGG11\* | 100 / partial | 1-class non-IID | To 84% (IID) | UL Bytes (↓) | **183.9 MB** (199.5× vs baseline) | Not reported |
| `R017` | `M009` | `P031` | Sec 6 | CIFAR-10 (rc-NIID 0.1) | MobileNet | 3 tiers | Resource-corr. NIID | Fixed budget | Acc (↑) / Parity | **72.4%** (79/70/68% vs HeteroFL 53.0%) | Not reported |

### 4C. Compact Comparison of Closest Methods to HeteroComp-FL

| Method (`ID`) | Specific Overlap | What It Demonstrated | Unresolved Outcome / Gap |
| --- | --- | --- | --- |
| **Wang et al. ICCC 2024** (`M019` / `P049`) | Joint sparsity + quantization under per-device energy cap | Joint $(\delta_n, b)$ beats quant-only & sparse-only in convergence time on IID MNIST | Forces **uniform $b$** across all clients; no EF; centralized server TDMA/DVFS solver; no hard $T_{\max}$; IID-only |
| **ANC** (`M018` / `P060`) | Wireless delay + energy + sparse + $n$-ary quant + EF | Fast convergence and interference immunity on 15-client IID MNIST/CIFAR-10 | **Fixed 10% sparsity**; centralized server Hungarian RB/power solver; IID-only |
| **FL-CATE** (`M013` / `P054`) | Client-local wireless/energy-adaptive Top-$B$ + EF (IEEE IoT-J 2025) | 87.5%–94.2% cost savings vs FedAvg on 5–25 IID clients | **FP32 sparsification only** (no quantization); unconstrained ratio (no hard $T_{\max}, E_{\max}$); IID-only |
| **FedSparQ** (`M022` / `P063`) | Adaptive sparsification + quantization + EF on non-IID | 90% byte cut & +11.8 pp non-IID CIFAR-10 gain over FedAvg | **Fixed FP16** (6 B/coord); no wireless rate, hard $T_{\max}$, or $E_{\max}$; 3-client eval |
| **FedAdaptQ** (`M020` / `P061`) | Adaptive Top-$K$ + layer quant on UCI-HAR | 92.17% acc & lower comm time vs FedAvg on UCI-HAR | **No EF**, no convergence proof, no hard $(T_{\max}, E_{\max})$, no compression baselines |
| **adaMC** (`M021` / `P062`) | Adaptive sparsification for IoT FL (IEEE IoT-J 2025) | Beats Adaptive TopK on CIFAR-10 at +0.0031 s parallel latency | **FP32 sparsification only**; +2 MB aux net; no hard $(T_{\max}, E_{\max})$; 5–10 clients |
| **LAQ-HC** (`M011` / `P052`) | Adaptive per-client quantization under BW cap | 1.66×–2.24× runtime speedup vs QSGD | **Quantization-only**; no EF; server GKP solver; no per-device energy/deadline |
| **FedRIC** (`M017` / `P059`) | Hard wireless deadline + quantized AGD | Meets 1 s Near-RT RIC deadline (0.81 s, 96.76% acc) | O-RAN hierarchy + server UA/CBA; global descending $b$; no sparsity, EF, or energy cap |

### 4D. Corpus Accounting & Exclusion Ledger

* **Included in Method Index (`M001`–`M022`):** `P018`, `P020`, `P021`, `P031`, `P032`, `P033`, `P034`, `P035`, `P037`, `P038`, `P039`, `P040`, `P042`, `P043`, `P044`, `P045`, `P049`, `P052`, `P053`, `P054`, `P055`, `P056`, `P057`, `P058`, `P059`, `P060`, `P061`, `P062`, `P063` (29 unique papers + 2 duplicates `prp (100)`, `prp (107)` = 31 records).
* **Excluded from SOTA Compression Matrix with Explicit Reason (34 unique papers):**
  * *Datasets & Frameworks (4):* `P003` (UCI-HAR), `P004` (WISDM v2.0), `P005` (Edge-IIoTset), `P010` (Flower).
  * *Surveys & Taxonomies (4):* `P006`, `P007`, `P008`, `P009`.
  * *Foundational / Non-IID / Optimization Theory Only (6):* `P001` (EF21-P bidirectional theory), `P017`, `P019`, `P024` (Digital vs Analog theory), `P036` (Structured/Sketched), `P041` (MARINA).
  * *Orthogonal Mechanisms — Client Selection / Model-Het / Async / Analog AirComp / Resource-Only (20):* `P002`, `P011`, `P012`, `P013`, `P014`, `P015`, `P016`, `P022`, `P023`, `P025`, `P026`, `P027`, `P028`, `P029`, `P030`, `P046`, `P047`, `P048`, `P050`, `P051`.
* **Unresolved in Current Context (57 records):** Logged in Section 2.3.
* **Total Accounted:** $31 + 34 + 57 = \mathbf{122}$ records.

---

## 5. Testing and Locking Research Gaps for HeteroComp-FL

### 5.1 Candidate Gap Evaluations

#### `G001` — Client-Local Joint $(k_i, b_i)$ Compression Under Simultaneous Hard Deadlines and Energy Caps

1. **Exact Claim *(superseded by Section 7 Path A Hardened)*:** Within the reviewed 2017–2026 FL compression literature, no single-tier digital FL method enables resource-constrained IoT clients to locally select *both* per-client Top-$k$ sparsity $k_i$ and quantization bit-width $b_i \in \{2,4,8\}$ *(updated to online selection over $\{1, 2, 4\}$-bit Golomb-Rice/bitmask compression in Section 7)* to minimize exact wire-bit compression distortion subject to hard per-round deadlines ($T_{\max}$, with TX energy reported as a measured secondary outcome per Audit `F3`), paired with staleness-aware contractive error feedback under non-IID IoT partitions.
2. **Strongest Counterexample Test:**
   * **Wang et al. (ICCC 2024, `P049` / `M019`)** jointly optimizes sparsity $\delta_n$ and bit-width under energy caps, *but* forces a **uniform bit-width $b$ across all clients**, uses unbiased Rand-$k$ **without error feedback**, requires a centralized server TDMA/DVFS dual+Newton solver knowing global norms/CSI, has no hard per-round deadline $T_{\max}$, and evaluates only 10-user IID MNIST.
   * **ANC (`P060` / `M018`)** enforces wireless delay and energy caps with $n$-ary quantization and residual accumulation, *but* fixes Top-$k$ sparsity at **10%**, relies on a centralized server OFDMA Hungarian RB/power solver, and evaluates only 15-client IID vision tasks.
   * **FL-CATE (`P054` / `M013`)** performs client-local wireless/energy-adaptive Top-$B$ + EF, *but* is **FP32 sparsification-only** (no quantization) and optimizes an unconstrained ratio rather than enforcing hard $(T_{\max}, E_{\max})$.
   * **FedSparQ (`P063` / `M022`)** and **FedAdaptQ (`P061` / `M020`)** combine adaptive sparsification and quantization, *but* neither enforces wireless rate, hard $T_{\max}$, or $E_{\max}$ constraints (`FedSparQ` fixes FP16; `FedAdaptQ` omits EF).
3. **Evidence Trace:** Supported by full-text inspection of `P052`–`P063` and digest inspection of `P034`, `P040`, `P049`, `P050`, `P051` (`R001`–`R017`). *Caveat:* 57 earlier corpus records (Batches 1–10) were not surfaced in this retrieval window; however, all 2024–2026 target competitors (`P049`, `P052`–`P063`) were inspected directly.
4. **Decisive Experiment:** Compare **HeteroComp-FL** against **FedSparQ** (with/without FedProx), **FedAdaptQ**, **FL-CATE**, **adaMC**, and **Top-$k$ + fixed 4-bit + EF** under matched hard $(T_{\max}, E_{\max,i})$ and matched average uploaded bytes on UCI-HAR, WISDM-P, and Edge-IIoTset (Track A natural + Track B $N=100, \alpha=0.1$). *Falsification condition:* If fixed 4-bit + adaptive Top-$k$ + EF (or `FedSparQ` scaled to matched bytes) achieves equal or better bytes-to-target and deadline-miss rate across $\ge 2$ of 3 datasets, the joint $(k_i, b_i)$ contribution of HeteroComp-FL is undermined.
5. **Verdict:** **Locked** (within the inspected 2017–2026 scope; note the literature gap is locked, while the hypothesis that HeteroComp-FL closes it empirically remains to be tested in code).

#### `G002` — True Wire-Bit Index Accounting (Bitmask vs. Index-List Crossover) in Joint Sparse-Quantized FL

1. **Exact Claim:** Existing joint sparse-quantized IoT FL papers (`P049`, `P061`, `P063`) either charge fixed 32-bit indices per kept coordinate (`FedSparQ`: $6|I_k^t|$ bytes) or theoretical entropy bounds ($k \log_2(de/k)$) without enforcing exact wire-bit crossover ($\min(\lceil \log_2 d \rceil k, d)$) inside a hard-deadline feasibility solver.
2. **Strongest Counterexample:** `P040` (`STC`) and `P053` (`BiPruneFL`) use Golomb-Rice run-length coding for exact wire-level sparse indices, and `P054` (`FL-CATE`) models exact IEEE 802.15.4 packetization with $\lceil \log_2 d \rceil$ indices.
3. **Verdict:** **Provisional** — Good engineering hygiene for HeteroComp-FL, but `P040`, `P053`, and `P054` already address wire-level index/packet accounting; not strong enough to serve as a standalone primary research gap.

#### `G003` — Standardized Non-IID IoT Benchmarking (UCI-HAR, WISDM v2.0, Edge-IIoTset) Under Hard Deadlines

1. **Exact Claim:** Recent adaptive FL compression papers (`P054`, `P055`, `P060`, `P062`, `P063`) evaluate primarily on IID or small-client vision datasets (MNIST/CIFAR-10) rather than multi-domain IoT sensor/intrusion benchmarks under matched deadline and energy budgets.
2. **Strongest Counterexample:** `P061` (`FedAdaptQ`) evaluates on UCI-HAR (30 clients, $\alpha=0.5$) and `P015` (`FedBalancer`) evaluates on a 21-phone UCI-HAR testbed, though neither tests WISDM v2.0 + Edge-IIoTset under joint $(T_{\max}, E_{\max})$ compression.
3. **Verdict:** **Locked (Secondary / Evaluation Gap)** — Defensible as a supporting empirical motivation alongside `G001`.

#### `G004` — Global $\sum p_i \gamma_i^t$ Server Normalization

1. **Exact Claim:** Reweighting server aggregation by $\sum p_i \gamma_i^t$ stabilizes heterogeneous compression under non-IID data.
2. **Strongest Counterexample:** Forensic audit in Spec v3.0 proved the global scalar denominator $\sum p_i \gamma_i^t$ merely inflates the learning rate by $1/\bar{\gamma}^t$ and breaks step-size stability, while contractive error feedback (`P040`, `P042`, `P043`) already preserves discarded coordinates.
3. **Verdict:** **Rejected** — Mathematically flawed premise; already removed in HeteroComp-FL Spec v3.0.

### 5.2 Gap Decision Table

| Gap ID | Exact claim | Closest prior work | Evidence IDs | Decisive experiment | Verdict |
| --- | --- | --- | --- | --- | --- |
| `G001` | No single-tier digital FL method performs client-local online mixed-precision Top-$k$ + bit-width selection ($b_i \in \{1,2,4\}$) under lossless Golomb-Rice/bitmask wire coding and hard wireless deadlines ($T_{\max}$) with contractive EF on non-IID IoT *(see Section 7 Path A Hardened)* | `P049` (`M019`), `P060` (`M018`), `P054` (`M013`), `P063` (`M022`), `P061` (`M020`), `AnycostFL`, `STC`, `SQFL`, `JointSQ` | `P049`, `P052`–`P063`; `R001`–`R015`; Section 7 | HeteroComp-FL vs. `stc_capped_gr`, `topk2_capped_gr`, `AnycostFL`, `FedSparQ`, `FedAdaptQ`, `FL-CATE`, `adaMC` under matched Golomb-Rice wire coding & tight deadlines | **Locked (Primary)** |
| `G002` | Joint sparse-quantized FL lacks exact wire-bit bitmask/index-list crossover inside hard-deadline solvers | `P040` (`M005`), `P053` (`M012`), `P054` (`M013`) | `P040`, `P053`, `P054`, `P063` | Ablate exact $\min(\lceil\log_2 d\rceil k, d)$ vs. naive 32-bit index list on deadline-miss rate | **Provisional** |
| `G003` | Adaptive FL compression lacks standardized multi-domain non-IID IoT evaluation under matched deadline/energy budgets | `P061` (`M020`), `P015` (`FedBalancer`) | `P003`–`P005`, `P015`, `P054`, `P060`–`P063` | Two-track evaluation (natural + $N=100, \alpha=0.1$) on UCI-HAR, WISDM-P, Edge-IIoTset | **Locked (Secondary)** |
| `G004` | Global $\sum p_i \gamma_i^t$ server normalization stabilizes heterogeneous compression | `P042`, `P043`, Project Audit v3.0 | `P040`, `P042`, `P043` | N/A (mathematically refuted) | **Rejected** |

### 5.3 Primary Gap and Manuscript-Ready Problem Statement

* **Selected Primary Gap:** **`G001`**
* **Two-Sentence Manuscript-Ready Problem Statement:**\
  *Existing communication-efficient federated learning frameworks either adapt sparsity or quantization independently, fix precision across clients, or rely on centralized server-side resource solvers that cannot enforce simultaneous hard per-round deadlines and device energy budgets on heterogeneous IoT hardware. Consequently, there remains a need for a lightweight, client-local controller that jointly selects per-client Top-$k$ sparsity and quantization bit-width under exact wire-bit, deadline, and energy constraints while preserving convergence on non-IID IoT data via staleness-aware contractive error feedback.*

---

## 6. Final Verification Audit

* [x] **122-Record Accounting Reconciled:** 12 Full Text + 50 Prior Analysis (48 unique + 2 exact duplicates `prp (100)`, `prp (107)`) + 3 Bibliographic/Cross-Ref Only + 57 explicitly logged Unresolved records = **122 records**. Zero fabricated entries.
* [x] **Analysis & Matrix Coverage:** All 63 located unique papers have structured entries in Section 2 and are linked to Section 4A/4B or the Section 4D Exclusion Ledger; all 57 unresolved records are explicitly listed.
* [x] **No Inflated Evidence Counts:** Exact duplicates (`prp (100)`, `prp (107)`) merged; journal extensions (`P054`, `P055`) distinguished from conference predecessors (`P038`); all results in Table 4B trace to exact source locators.
* [x] **Locked Gaps Verified:** `G001` (Primary) and `G003` (Secondary) trace to inspected primary evidence, survive the strongest 2024–2026 counterexamples (`P049`, `P054`, `P060`, `P061`, `P062`, `P063`), and include explicit falsification experiments.

---

## 7. External Audit Addendum (Dec 14, 2026)

Following an independent pre-Step-D3 external audit (`F1`–`F6`) and Validation-only bake-offs ([`experiments/BAKEOFF_V1_REPORT.md`](../experiments/BAKEOFF_V1_REPORT.md), [`experiments/BAKEOFF_V2_REPORT.md`](../experiments/BAKEOFF_V2_REPORT.md)), the literature framing and citation metadata are hardened to **Path A Hardened**:

### 7.1 Updated Gap Framing (**Path A Hardened**)
- **Hardened Scope Title:** *Online Mixed-Precision Top-$k$ Compression with Lossless Golomb-Rice Wire Coding for Deadline-Constrained Non-IID IoT Federated Learning*.
- **Removed Vacuous Claims (`F2`, `F3`, `F4`):**
  1. **Dropped `"Energy-Aware"` hard-constraint claim (`F3`):** Across all `60` Validation runs in `bakeoff_v1`, `Energy-Bind % = 0.0%` (`0.5 W × 1.5s ≪ 3.0 J`). `HeteroComp-FL` solves **deadline-constrained** uplink bit budgets (with `0.85` CSI backoff under `±15%` CSI noise, `F11`) and reports TX/active energy (J) strictly as a **measured secondary outcome**.
  2. **Dropped `"closed-form"` label & full-participation Theorem 1 (`F2`, `F4`):** Replaced with **online mixed-precision Rate-Distortion grid search** (`{sp_1b, sp_2b, sp_4b}` $\cup$ `{dense_1b, dense_2b}`), concise **Proposition 1** (Dual-Init 1-step 2-bit calibration & strict contraction), runtime $\delta_{\min}=0.05$ check, and direct citation of **`Fed-EF`** (Li & Li, `arXiv:2211.14292`) for partial-participation non-convex convergence.

### 7.2 Preprint Upgrade
- **`FedSparQ` (`P063` / `M022`):** Upgraded from `arXiv:2511.05591` to peer-reviewed *Proc. 3rd IEEE Int. Conf. on Federated Learning Technologies and Applications (FLTA)*, Dubrovnik, Croatia, Oct. 2025, pp. 364–372, DOI: `10.1109/FLTA67013.2025.11336403`.

### 7.3 Explicit Positioning Against Canonical & 2023–2025 Literature

| Reference | Venue / Identifier | Core Mechanism | Explicit Contrast vs. `HeteroComp-FL` (Path A Hardened) |
| :--- | :--- | :--- | :--- |
| **`AnycostFL`** (Li et al.) | *IEEE INFOCOM* 2023 (`arXiv:2301.03062`, DOI `10.1109/INFOCOM53939.2023.10229017`) | Offline channel-rate-to-compression-level mapping across discrete precision/sparsity presets | Offline rate map ignores online gradient-tail sensitivity and lacks runtime $\delta_{\min}=0.05$ contraction verification (`5%–8%` drops in `bakeoff_v1`) |
| **`STC`** (Sattler et al.) | *IEEE TNNLS* 2020 (`arXiv:1903.02891`) | Fixed `Top-k` 1-bit ternary + Golomb-Rice delta coding + Error Feedback | Static `1-bit` stalls on noisy multi-class gradients under tight capped budgets (`stc_capped_gr` failed both `WISDM-W` regimes `4/6` & violated $\delta_{\min}$ on `4/6` in `bakeoff_v2`) |
| **`Fed-EF`** (Li & Li) | `arXiv:2211.14292` (2022) | Biased contractive compression + Error Feedback under partial client participation | Provides the exact partial-participation non-convex convergence foundation; does not specify wireless deadline budgets, CSI backoff, Golomb-Rice parity, or online `{1b, 2b, 4b}` selection |
| **`SQFL`** (Marnissi et al.) | *IEEE OJ-COMS*, Vol. 5, pp. 4307–4321, 2024 | Joint sparsity + quantization over idealized wireless allocations | Relies on idealized entropy/coordinate proxies rather than exact Golomb-Rice + bitmask wire packing, Dual-Init 2-bit calibration, and real Raspberry Pi Zero 2 W timing |
| **`JointSQ`** (Xie et al.) | *CVPR* 2024 (DOI `10.1109/CVPR52733.2024.00552`) | Joint sparsification + quantization under vision/data-center training regimes | Not designed for 3-tier IoT deadline constraints, CSI backoff (`0.85`), lossless Golomb-Rice crossover, or MCU-scale (`<=25k`-param) non-IID sensor/IDS workloads |
| **`GRACE-FL`** (Thakur et al.) | *IEEE TAI* 2025 (DOI `10.1109/TAI.2025.3636489`) | Adaptive gradient compression for federated wireless/edge training | Does not combine client-local `{sp_1b, sp_2b, sp_4b}` Rate-Distortion selection with Dual-Init 2-bit contraction parity (`Prop. 1`) and `F5`-clean Edge-IIoTset + Pi Zero 2 W hardware profiling |
| **`EFSkip`** (Bao et al.) | *AAAI* 2025 (DOI `10.1609/aaai.v39i15.33700`) | Periodic/adaptive update skipping with Error Feedback to reduce communication rounds | Reduces round frequency via skipping rather than adapting per-round Golomb-coded sparsity & bit-width inside a hard per-round wireless deadline $T_{\max}$ |
