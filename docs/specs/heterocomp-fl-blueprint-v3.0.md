> **Historical Archive:** Captures pre-Protocol v7 state; superseded by [docs/PROTOCOL_V7.md](../PROTOCOL_V7.md) and [experiments/P2_MASTER_SUMMARY.md](../../experiments/P2_MASTER_SUMMARY.md) (765/765 runs complete).

# HeteroComp-FL: Master Research & Publication Blueprint (Final Spec v3.0 — Audit-Hardened)

**Working Title:** HeteroComp-FL: Deadline- and Energy-Aware Joint Sparsification and Quantization for Non-IID Federated IoT\
**Primary Target Venue:** *IEEE Internet of Things Journal* (Q1, JIF \~8.7, CiteScore \~16.3, **\$0 APC** via Traditional/Subscription route, **strict 8-page limit** before mandatory \$175/page overlength fee, \~6.9 weeks average to first decision, \~3–5 months total including revision)\
**Primary Zero-Fee Fallback Venue:** *Elsevier Ad Hoc Networks* (Q1 Scopus, CiteScore \~9.9–10.8, IF \~5.4, **\$0 APC** via Subscription route, **no page-limit fees**, \~49 days decision after review, \~124 days submission-to-acceptance)\
**Fast Short-Format Alternative:** *IEEE Communications Letters* (\~4–6 weeks first decision, \$0 APC up to 4 pages, \$220 for page 5)\
**Strategic Context:** Anchored in Beijing Institute of Technology (BIT) research strengths (intelligent wireless/IoT networking, edge intelligence, distributed learning). Scoped as a **single-claim systems-model and algorithm paper** backed by reproducible FL simulations *plus* real hardware runtime/memory/power profiling on an accessible edge board (e.g., Raspberry Pi Zero 2 W / Jetson) so reviewers cannot dismiss it as pure synthetic simulation.

---

## 1. Complete History of Master Prompts (Phases A–H)

### 1.1 Prompt A — Initial Research Topic Discovery (BIT Context)

```markdown
Act as an academic research advisor in Computer Science and Information Engineering at Beijing Institute of Technology (BIT). Help me narrow down a novel, feasible research topic at the intersection of **Machine Learning** and **Networking** (including edge/wireless/IoT/distributed systems or AI-driven network optimization).

Context about me and my constraints:
- Target venue / program level: [e.g., Master's thesis / graduate research paper / workshop or conference submission]
- Compute & hardware budget: [e.g., single mid-range GPU / cloud GPU hours / simulation or testbed only]
- Preferred evaluation setup: [e.g., ns-3 / Mininet / Sionna / wireless or IoT datasets / real hardware testbed]
- Core strengths & tools: [e.g., Python, PyTorch, reinforcement learning, GNNs, streaming/edge inference, network protocols]
- Timeline & target deliverable: [e.g., 3–6 months to prototype & paper draft]

Tasks:
1. Propose **4 concrete research topics** bridging Machine Learning and Networking that align with active directions at BIT (such as intelligent wireless/MIMO/RIS networks, edge/IoT intelligence, federated/distributed learning over networks, or network security/anomaly detection).
2. For each topic, state:
   - **Core problem & why existing ML/networking baselines fall short**
   - **Proposed technical hypothesis or mechanism**
   - **Datasets, simulators, or testbeds** needed
   - **Concrete evaluation metrics** and **main feasibility risks**
3. Rank the 4 topics by novelty-to-effort ratio given my compute and timeline constraints, and recommend a 2-week literature-and-baseline validation sprint for the top pick.
```

### 1.2 Prompt B — Calibrating for Zero-APC Q1 Journals

```markdown
Act as a senior academic advisor and peer reviewer for Q1 IEEE, Elsevier, and ACM journals in Computer Science, Communications, and Networking, with familiarity with research directions at Beijing Institute of Technology (BIT). Help me identify a publishable research topic at the intersection of **Machine Learning** and **Networking** specifically calibrated for a **Q1 zero-fee (no-APC) journal** (either a subscription hybrid journal under the traditional no-fee model or a diamond open-access venue).

Context & constraints:
- Target venue tier: Q1 SCI / Scopus journal with $0 publication cost (e.g., IEEE Transactions / IEEE Internet of Things Journal / Elsevier Computer Networks / Ad Hoc Networks / Future Generation Computer Systems, or diamond OA like JMLR / JAIR).
- Compute & hardware budget: [e.g., 1–2 mid-range GPUs / cloud GPU hours / simulation-based evaluation]
- Preferred tools & frameworks: [e.g., Python, PyTorch, ns-3, Mininet, Sionna, Flower (FL), PyG]
- Timeline: [e.g., 4–6 months to complete experiments and full journal manuscript]

Tasks:
1. Propose **4 novel research topics** bridging ML and Networking that meet Q1 journal standards (requiring theoretical/algorithmic depth, realistic system constraints, and strong ablation/generalization experiments rather than simple dataset-fitting).
2. For each topic, provide:
   - **Research Gap & Why SOTA Baselines Fail:** Specific bottleneck in current ML-for-networking literature.
   - **Core Technical Contribution:** The exact mechanism, optimization formulation, or learning architecture to propose.
   - **Q1-Grade Experimental Setup:** Public benchmarks/simulators, at least 4 strong baselines to compare against, and required ablation/scalability studies.
   - **Best-Fit Zero-APC Q1 Target Journals** (2–3 specific titles) and why the scope matches.
3. Evaluate each topic's **desk-rejection risk** (e.g., weak theoretical justification, toy simulation setup, or narrow scope) and rank them by feasibility within my compute and timeline constraints.
```

### 1.3 Prompt C — Fast-Turnaround, High-Acceptance Q1 Strategy

```markdown
Act as a senior academic advisor and Associate Editor for fast-turnaround Q1 IEEE and Elsevier journals in Computer Science, IoT, and Networking, familiar with research at Beijing Institute of Technology (BIT). Help me select a high-acceptance-probability, fast-to-execute research topic at the intersection of **Machine Learning** and **Networking** tailored for a **zero-APC Q1 journal with a fast review cycle (under ~2–4 months to first decision)**.

Context & constraints:
- Target venues (Zero-APC under traditional subscription route, fast turnaround):
  1. IEEE Internet of Things Journal (~6.9 weeks average to first decision; Note: avoid mandatory over-length page fees by keeping within 8 pages or targeting Elsevier venues with no page charges)
  2. IEEE Communications Letters / IEEE Wireless Communications Letters (4–5 page short format, ~4–6 weeks first decision, zero APC)
  3. Elsevier Ad Hoc Networks (~7–8 weeks first review round, ~4–5 months total to accept, zero APC, no page charges)
  4. Elsevier Computer Networks (~14 weeks turnaround, high volume ~760 papers/yr, zero APC, no page charges)
- Compute & timeline: [e.g., 1–2 mid-range GPUs / cloud GPU hours; want experiments + full draft done in 8–12 weeks]
- Preferred stack: [e.g., Python, PyTorch, Flower (FL), PyG, ns-3, Sionna, public IoT/traffic datasets]

Tasks:
1. Propose **4 "fast-track" research topics** bridging ML and Networking designed to **avoid slow multi-round major revisions** (e.g., clear problem formulation, reproducible public benchmarks, strong ablations, and realistic system overhead metrics so reviewers cannot fault missing hardware testbeds).
2. For each topic, specify:
   - **Why it gets accepted quickly:** Clear gap + clean, indisputable experimental proof that fits a 6–10 page journal paper (or 4-page IEEE Letter).
   - **Proposed Method:** Lightweight, well-motivated ML/optimization mechanism (avoid overly complex, fragile architectures that invite reviewer skepticism).
   - **Fast-Execution Experiment Plan (4–6 weeks):** Exact public datasets/simulators, 4–5 standard baselines, and exact metrics (accuracy/reward + latency, communication cost, energy/FLOPs).
   - **Best-Fit Fast Q1 Journal** from the list above and why it matches that editor lane.
3. Rank the 4 topics by **Time-to-Acceptance** (experiment speed + low revision risk) and give a week-by-week 8-week execution plan for the #1 pick.
```

### 1.4 Prompt D — Deep Technical Verification & Specification Pass

```markdown
We are selecting **Topic 1: HeteroComp-FL (Deadline-Aware Joint Sparsification and Quantization for Non-IID Federated IoT)** targeting **IEEE Internet of Things Journal** (8-page limit, subscription route for $0 APC), with **Elsevier Ad Hoc Networks** as the zero-fee fallback.

Before I begin coding the Flower testbed, do a deep technical verification and specification pass to eliminate any desk-rejection or major-revision risks:
1. **2024–2026 Literature Differentiation & Modern Baselines** (5–6 recent papers + comparison table + 2 modern baselines).
2. **Exact Mathematical Formulation & Lightweight Controller** (delay, energy, payload, closed-form solver, error feedback, server aggregation).
3. **Convergence Analysis Blueprint** ($O(1/\sqrt{T})$ non-convex rate).
4. **Realistic IoT Network & Hardware Parameters** (grounded device tiers, wireless traces, IoT datasets).
5. **8-Page IEEE IoT-J Section & Figure Budget**.
```

### 1.5 Prompt E — Pre-Implementation Edge-Case & Ambiguity Audit

```markdown
Audit every remaining ambiguity, edge case, and methodological question across:
1. Unresolved Systems & Protocol Assumptions (downlink, sampling, synchronous vs. asynchronous, packet framing/retransmission, heterogeneous tiers).
2. Algorithmic & Mathematical Edge Cases (gradient SNR edge cases, index encoding & quantization clipping, aggregation stability, convergence assumptions).
3. Dataset, Partitioning & Baseline Fairness Questions (UCI-HAR, WISDM, Edge-IIoTset splits, Dirichlet skew, model sizes, matched-bytes vs. matched-rounds fairness).
4. Ablation, Metric & Reviewer-Defense Questions.
5. Interactive Clarification List grouped by **Must Decide Before Coding** vs. **Can Tune During Pilot**.
```

### 1.6 Prompt F — Final Practical & Simulation Sanity Pass

```markdown
Audit my **HeteroComp-FL** pre-coding spec against these final practical details:
1. Separate **simulated IoT time/bytes/energy** (`sim_*`) from **actual host execution time** (`host_*`) in Flower (`flwr run`).
2. Define a **single unambiguous target score** per dataset, including right-censoring rules if a baseline never reaches the target.
3. Verify the 150–250 word single-paragraph abstract plan and 8-page IEEE two-column layout.
4. List subtle bugs likely to happen when a client drops out ($k_i = 0$) or when $\hat{g}_i^t$ is all zeros.
```

### 1.7 Prompt G — End-to-End Publication Stage & Risk Audit

```markdown
Audit **all remaining publication stages** and list every question or requirement I should clarify before and during execution across:
1. Data & Preprocessing Stage (versions/licenses, leakage-free splits, missing-class handling, model parameters/FLOPs).
2. Experiment & Baseline Stage (implementation plan, tuning parity, pilot pass/fail gates).
3. Manuscript, Page-Budget & Submission Stage (IEEEtran formatting, $175/page overlength fee beyond 8 pages, subscription $0 APC selection, ORCIDs, data/code/ethics/AI disclosures).
4. Peer-Review & Revision Stage (right-censored reporting, reviewer pushes, 3-column point-by-point rebuttal format).
```

### 1.8 Prompt H — Post-Audit Spec v2 Lock

```markdown
Resolve the 5 remaining post-audit questions to freeze Spec v2:
1. Post-Audit Role of Gradient SNR & Contraction Guarantee.
2. Exact Dataset Splits, Windowing & Two-Track Client Counts.
3. Calibrated Hardware Tiers, Model Sizes, and Numerical Deadlines ($T_{\max}$, $E_{\max,i}$).
4. Fair Baseline Protocol for adaMC (IEEE IoT-J 2025) and FedSparQ (2025).
5. Final Frozen `config.yaml` Schema.
```

---

## 2. BIT Researchers & Candidate Topic Ranking

### 2.1 Verified BIT Faculty in ML, Networking & Adjacent Systems

* **Heng Liu (`0007`, School of Cyberspace Science and Technology, BIT; PhD 2022):** Focuses on MIMO/massive MIMO, reconfigurable intelligent surfaces (RIS), semantic communications, and AI-driven wireless networks with multiple 2024–2026 *IEEE Internet of Things Journal* publications. *(Distinct from **Liu Heng**, Associate Professor in the School of Information and Electronics, PhD 2006, who focuses on ad hoc networking and wireless positioning.)*
* **Yuanzhang Li (Associate Professor, School of Computer Science, BIT):** Focuses on network/storage and AI security, embedded systems, and cloud-edge federated learning / GNN security.
* **Ying Ma (Assistant Professor, School of Information and Electronics, BIT; MIDL Lab):** Focuses on lightweight and lifelong deep learning, reinforcement learning, and graph neural networks for signal processing and wireless communications.

### 2.2 Candidate Topic Ranking by Time-to-Acceptance

1. **Rank 1 — HeteroComp-FL (Selected):** Deadline- and energy-aware joint $(k_i, b_i)$ compression with contractive error feedback for non-IID federated IoT. Highest experiment speed, lowest revision risk, clean fit for *IEEE IoT-J* (8 pages) or *Elsevier Ad Hoc Networks*.
2. **Rank 2 — Queue-Aware Graph Digital Twin for IoT Tail-Latency Prediction:** Lightweight MPNN (<1M params) surrogate of `ns-3` predicting $p95/p99$ latency from topology, queue state, and traffic matrix.
3. **Rank 3 — Deadline-Aware Early-Exit Offloading for Edge Vision:** Early-exit CNN with contextual-bandit/threshold exit selection over Sionna Rayleigh/Rician wireless traces.
4. **Rank 4 — Distilled Graph RL for LEO Satellite Routing:** GNN routing policy distilled from an offline/shortest-path oracle across constellation snapshots in Hypatia or TLE-driven `ns-3`.

---

## 3. Forensic Five-Lens Audit Summary (Why Spec v2 Was Upgraded to v3.0)

Before writing code, a strict five-lens audit (**Expose, Autopsy, Devil's Advocate, Red Team, Brutal Honesty**) identified seven critical issues in Spec v2 that are resolved in **Spec v3.0** below:

1. **Expose (Zero Code Run Yet):** All prior metrics, deadlines, and accuracy claims are unverified until executed on real data. Stop prompt iteration immediately and execute data inspection + 50-round FedAvg sanity tests first.
2. **Devil's Advocate — Analytic Uniform-MSE Formula Is Wrong for Gradients:** The textbook uniform quantization formula $\frac{k A_i^2}{3(2^b-1)^2}$ overestimates MSE by $5\times\text{–}20\times$ on heavy-tailed neural gradients. For $d \le 25,000$, actually quantizing Top-$k_{\max}(b)$ for each $b \in \{2,4,8\}$ and measuring **exact empirical MSE** $\|r_i^t - \hat{g}_i^t\|_2^2$ takes microseconds on CPU/MCU—making the analytic MSE approximation and $M=4$ micro-batch SNR overhead unnecessary. *(Optional SNR-guided thresholding is kept strictly as an ablation, not a mandatory ESP32-S3 compute penalty.)*
3. **Red Team — Bitmask vs. Index-List Crossover Is $1/\lceil \log_2 d \rceil \approx 6.7\%$, Not $25\%$:** The Shannon entropy term $k \log_2(de/k)$ cannot be sent without arithmetic coding. On the wire, raw coordinate indices take $w_{\text{idx}} = \lceil \log_2 d \rceil$ bits each ($15\text{ bits}$ for $d = 25,000$). Thus, an index list costs $k \lceil \log_2 d \rceil$ bits while a dense bitmask costs $d$ bits; their true crossover is $k/d = 1/\lceil \log_2 d \rceil \approx 0.067$.
4. **Red Team — Edge-IIoTset Preprocessed CSV Ordering Trap:** The 61-feature ML CSV (`DNN-EdgeIIoT-dataset.csv`) omits `frame.time` and is sorted by `Attack_type` in standard distributions. Blindly slicing contiguous rows creates pure single-class clients. **Fix:** Inspect CSV columns first; if session/device IDs are absent, build natural clients via **stratified capture-chunking or controlled Dirichlet partitioning** rather than raw row slicing.
5. **Red Team — Stale Residual Shock After Consecutive Dropouts ($k_i = 0$):** Carrying $e_i^t = e_i^{t-1}$ indefinitely across multiple faded rounds injects stale gradients computed against outdated global models when a device reconnects. **Fix:** Apply multiplicative staleness decay $e_i^t = \rho_{\text{stale}} e_i^{t-1}$ ($\rho_{\text{stale}} = 0.9$) on skipped rounds and cap residual norm $\|e_i^t\|_2 \le C_{\text{res}}\|g_i^t\|_2$.
6. **Red Team — $\alpha_i^*$ Rescaling Non-IID Amplification:** Unbounded scalar projection $\alpha_i^* = \langle r_i, \hat{g}_i \rangle / \|\hat{g}_i\|_2^2$ can exceed $1.0$ ($1.3\text{–}1.8$), giving heavily compressed non-IID clients a larger effective step size. **Fix:** Clamp $\alpha_i^* \in (0, 1.0]$ (shrinkage-only rescaling) so no client ever exceeds unit gradient gain.
7. **Devil's Advocate — Pure Python Simulation vs. IoT-J Systems Credibility:** To prevent desk rejection as a "pure synthetic simulation," measure real wall-clock latency, peak RAM, and power/energy of the compression controller + Top-$k$ + quantizer on at least one physical edge board (e.g., Raspberry Pi Zero 2 W or Jetson) and report it alongside the Flower simulation.

---

## 4. 2024–2026 Literature Positioning & Fair Baseline Rules

### 4.1 Differentiation Against Verified 2024–2026 Literature

| Paper | Venue / Year | Core Mechanism | Hard Deadline & Energy? | Joint Per-Client $(k_i, b_i)$? | Clean Differentiation of HeteroComp-FL |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FedRIC** (`arXiv:2610.20530`) | 2026 | Compressed GD + O-RAN slice-aware resource allocation + DU/CU hierarchy | Hard RIC timing | No (coupled to O-RAN slices) | Single-tier IoT with device-local exact-distortion $(k_i, b_i)$ selector & per-device energy cap; no O-RAN hierarchy or resource-block solver. |
| **adaMC** (`IEEE IoT-J`, Vol. 12(14)) | July 2025 | Auxiliary-network layer-wise sparsification + bias correction for IoT FL | Resource-aware, no hard $T_{\max}$ | Partial (sparsification ratio) | Joint Top-$k$ + bit-width selection solved locally under hard deadline + energy constraints without auxiliary network training. |
| **ANC** (`IEEE TMC`, `10.1109/TMC.2024.3382776`) | 2024 | Adaptive $n$-ary compression + server-side device/RB/power allocation | Energy-oriented | No (server-side joint radio/compression) | Eliminates server-side MINLP/resource-block optimization; each client computes its own feasible $(k_i, b_i)$ locally. |
| **AdapComFL** (`arXiv:2405.03248`) | May 2024 | Bandwidth prediction + adaptive compression under dynamic links | Dynamic bandwidth, no hard $T_{\max}$ | No | Uses instantaneous uplink rate under a hard deadline $T_{\max}$ and energy cap $E_{\max,i}$. |
| **Isik et al.** (`AISTATS`, PMLR 238) | 2024 | Side-information-based adaptive bit allocation | No IoT deadline/energy model | No (bit allocation only) | Jointly selects sparsity $k_i$ and bit-width $b_i \in \{2,4,8\}$ subject to exact wireless wire-bit and energy budgets. |
| **FedSparQ** (`arXiv:2511.05591`) | Nov 2025 | EMA threshold sparsification + FP16 quantization + error feedback (+ FedProx/momentum) | No deadline or energy budget | No (fixed FP16 precision) | Adapts both $k_i$ and $b_i \in \{2,4,8\}$ per client per round based on deadline and energy feasibility. |
| **FedAdaptQ** (`DCDH` Conf.) | May 2026 | Adaptive Top-$k$ + fine-grained quantization | No deadline/energy feasibility test | Adaptive $(k,b)$ without deadline solver | Enforces hard deadline & energy feasibility with explicit `no_update` dropout handling and guaranteed $\delta_{\min}$-contraction guard. |

**Core Introduction Positioning Sentence:**

> *"Unlike server-centric wireless FL frameworks (such as ANC and FedRIC) or unconstrained adaptive compressors (such as adaMC, FedSparQ, and FedAdaptQ), HeteroComp-FL requires no server-side mixed-integer or resource-block solver: each IoT client locally selects its joint Top-$k$ sparsity and quantization bit-width $(k_i, b_i)$ under hard per-round deadline and energy budgets via exact wire-bit feasibility and empirical distortion minimization, while contractive error feedback preserves convergence under severe non-IID partitions."*

### 4.2 Complete Baseline Suite (7 Baselines, Matched-Bytes Primary)

All compression baselines receive **error feedback** (so gains are not artificially driven by error feedback alone) and are tuned to match HeteroComp-FL's average uploaded bytes per round within $\pm 2\%$ under an equal validation tuning budget:

1. **FedAvg:** Uncompressed weighted averaging over active clients.
2. **FedProx:** Proximal objective $\mu \|w - w^t\|^2$ with $\mu \in \{0.001, 0.01, 0.1\}$ tuned on validation.
3. **SCAFFOLD:** Client control variates; **do not** update control variates on dropped (`no_update`) clients.
4. **Top-$k$ + EF:** Fixed $k$ matched to HeteroComp-FL's average byte budget, with error feedback.
5. **QSGD + EF:** Stochastic uniform quantization ($b=4$ default / matched byte budget), with error feedback.
6. **FedSparQ (2025):** EMA layer-wise threshold sparsification + FP16 quantization + error feedback. Disable its FedProx and server-momentum add-ons in the main comparison (and include an ablation where *both* FedSparQ and HeteroComp-FL enable FedProx + server momentum).
7. **adaMC (IEEE IoT-J 2025):** Adapted to the single-server no-resource-block setting using its adaptive compression-ratio policy calibrated to match average uploaded bytes within $\pm 2\%$.

---

## 5. Audit-Hardened Mathematical Formulation (Spec v3.0)

### 5.1 Round Structure, Exact Wire Bits, Delay & Energy Model

* **Synchronous Round Barrier:**

  $$
  T^{\text{round}} = T^{\text{down}} + T^{\text{comp}} + T^{\text{up}} + T^{\text{agg}}
  $$

  $T_{\max}$ is defined consistently as the **per-client uplink deadline after local computation** ($T_i^{\text{comm}}(k_i, b_i) \le T_{\max}$), while downlink broadcast time $T^{\text{down}}$ is reported separately as a shared server cost.
* **Local Computation Time** (for $S = 15$ local mini-batch steps, $W_i$ FLOPs per step, effective throughput $F_i$ in FLOP/s):

  $$
  T_i^{\text{comp}} = \frac{S \, W_i}{F_i}
  $$
* **Exact Wire Payload in Bits** (with $w_{\text{idx}} = \lceil \log_2 d \rceil$, exact crossover $k_i / d > 1 / w_{\text{idx}}$, header $H = 48\text{ bytes} = 384\text{ bits}$, plus $32\text{ bits}$ for quantization scale $A_i$ and $32\text{ bits}$ if scalar rescaling guard $\alpha_i^*$ triggers):

  $$
  N_i^{\text{idx}}(k_i, b_i) = \min\!\left(k_i w_{\text{idx}},\, d\right) + k_i b_i
  $$

  $$
  N_i(k_i, b_i) = N_i^{\text{idx}}(k_i, b_i) + H_{\text{bits}} + 32 + 32 \cdot \mathbb{I}[\text{guard}_i]
  $$
* **Uplink Transmission Delay & Hard Deadline** (instantaneous rate $R_i(t)$ in **bit/s**, access delay $T_i^{\text{access}}$ in seconds):

  $$
  T_i^{\text{comm}}(k_i, b_i) = \frac{N_i(k_i, b_i)}{R_i(t)} + T_i^{\text{access}} \le T_{\max}
  $$
* **Device Energy Consumption & Unified Payload Bit Budget** (powers $P_i^{\text{comp}}, P_i^{\text{tx}}, P_i^{\text{circ}}$ in Watts, cap $E_{\max,i}$ in Joules):

  $$
  E_i(k_i, b_i) = P_i^{\text{comp}} T_i^{\text{comp}} + P_i^{\text{tx}} \frac{N_i(k_i, b_i)}{R_i(t)} + P_i^{\text{circ}} T_i^{\text{comm}}(k_i, b_i) \le E_{\max,i}
  $$

  Pre-compute the exact **maximum allowable payload bits** $B_i^{\max}$ (reserving $384 + 32 + 32 = 448\text{ bits}$ for header, scale $A_i$, and optional guard $\alpha_i^*$):

  $$
  B_i^{\text{time}} = R_i(t)\left(T_{\max} - T_i^{\text{access}}\right), \qquad B_i^{\text{eng}} = \frac{\left(E_{\max,i} - P_i^{\text{comp}} T_i^{\text{comp}} - P_i^{\text{circ}} T_i^{\text{access}}\right) R_i(t)}{P_i^{\text{tx}} + P_i^{\text{circ}}}
  $$

  $$
  B_i^{\max} = \left\lfloor \min\!\left(B_i^{\text{time}},\, B_i^{\text{eng}}\right) - 448 \right\rfloor
  $$

For $d \le 25,000$ parameters, evaluating exact empirical quantization error across $\mathcal{B} = \{2, 4, 8\}$ takes microseconds on CPU/edge hardware and avoids false uniform-distribution assumptions:

1. **Residual & Percentile Clipping:** Form $r_i^t = g_i^t + e_i^{t-1}$. Set quantization clip bound $A_i$ at the **$99.9\text{th}$ percentile** of $|r_i^t|$ (clipped to $[-A_i, A_i]$).
2. **Exact Feasible Coordinate Cap $k_i^{\max}(b)$ for Each $b \in \mathcal{B} = \{2, 4, 8\}$:** Because $N_i^{\text{idx}}(k, b) = \min(k w_{\text{idx}}, d) + k b \le B_i^{\max}$ is piecewise linear and strictly increasing in $k$:

   $$
   k_i^{\text{list}}(b) = \min\!\left(\left\lfloor \frac{d}{w_{\text{idx}}} \right\rfloor,\, \left\lfloor \frac{B_i^{\max}}{w_{\text{idx}} + b} \right\rfloor\right), \qquad k_i^{\text{mask}}(b) = \begin{cases} \min\!\left(d,\, \left\lfloor \frac{B_i^{\max} - d}{b} \right\rfloor\right), & B_i^{\max} > d \\ 0, & B_i^{\max} \le d \end{cases}
   $$

   $$
   k_i^{\max}(b) = \max\!\left(k_i^{\text{list}}(b),\, k_i^{\text{mask}}(b)\right)
   $$
3. **Exact Empirical Distortion Selection (Single Top-$k$ Sort):** Sort magnitudes $|r_i^t|$ descending **once** ($O(d \log k_{\max})$). For each $b \in \mathcal{B}$ with $k = k_i^{\max}(b) \ge 1$:
   * Form candidate $\hat{g}_i^{(b)} = Q_b(\mathrm{TopK}(r_i^t, k))$.
   * Compute **exact empirical compression MSE** $D_i^{\text{emp}}(b) = \|r_i^t - \hat{g}_i^{(b)}\|_2^2$.
   * Check contraction $\|r_i^t - \hat{g}_i^{(b)}\|_2^2 \le (1 - \delta_{\min})\|r_i^t\|_2^2$ ($\delta_{\min} = 0.05$). If violated, apply **clamped sparse scalar rescaling**:

     $$
     \alpha_i^* = \mathrm{clip}\!\left(\frac{\langle r_i^t, \hat{g}_i^{(b)} \rangle}{\|\hat{g}_i^{(b)}\|_2^2 + \epsilon},\; 0,\; 1.0\right), \qquad \hat{g}_i^{(b)} \leftarrow \alpha_i^* \hat{g}_i^{(b)}
     $$

     and re-verify contraction $D_i^{\text{emp}}(b) \le (1 - \delta_{\min})\|r_i^t\|_2^2$.
   * Select $b_i^* = \arg\min_{b \in \mathcal{B}_{\text{valid}}} D_i^{\text{emp}}(b)$. If $\mathcal{B}_{\text{valid}} = \emptyset$, emit `no_update`. *(Note: SNR-guided coordinate thresholding $\kappa_i$ is retained as a toggleable ablation option `use_snr_threshold` so its marginal utility can be tested empirically without burdening Tier-1 compute.)*

### 5.3 Explicit `no_update` Protocol, Staleness Decay & Unbiased Aggregation

* **Explicit `no_update` Protocol:** Every sampled client returns either `(valid_update, metadata)` or `(no_update, reason_code)` where `reason_code` $\in \{\texttt{energy\_exceeded}, \texttt{deadline\_exceeded}, \texttt{contraction\_infeasible}, \texttt{zero\_residual}\}$.
  * On `no_update`: client transmits only a 1-bit status flag + header ($385\text{ bits}$), applies staleness decay $e_i^t = \rho_{\text{stale}} e_i^{t-1}$ ($\rho_{\text{stale}} = 0.9$) to prevent stale gradient spikes after multi-round outages, and is excluded from the active set $\mathcal{S}_t$.
  * On `valid_update`: client updates $e_i^t = r_i^t - \hat{g}_i^t$ with norm cap $\|e_i^t\|_2 \le 5.0 \|g_i^t\|_2$.
* **Unbiased Active-Set Server Aggregation:** Let $\mathcal{S}_t$ be the set of sampled clients returning `valid_update`. If $|\mathcal{S}_t| = 0$, keep $w^{t+1} = w^t$. Otherwise:

  $$
  \tilde{p}_i = \frac{n_i}{\sum_{j \in \mathcal{S}_t} n_j}, \qquad \hat{G}^t = \sum_{i \in \mathcal{S}_t} \tilde{p}_i \hat{g}_i^t, \qquad w^{t+1} = w^t - \eta \, \mathrm{ClipNorm}(\hat{G}^t, C_{\max})
  $$

---

## 6. Convergence Theorem Blueprint (Full Participation)

* **Assumptions:** (A1) $L$-smooth $F(w) \ge F_*$; (A2) unbiased local stochastic gradients with variance $\le \sigma^2$; (A3) bounded heterogeneity $\frac{1}{N}\sum_i \|\nabla F_i(w) - \nabla F(w)\|^2 \le \zeta^2$; (A4) enforced contractive error feedback $\mathbb{E}\|r_i^t - \hat{g}_i^t\|^2 \le (1 - \delta_{\min})\|r_i^t\|^2$ with $\delta_{\min} = 0.05$.
* **Theorem 1:** With $S$ local steps and $\eta \le \min\!\left\{\frac{1}{4LS},\, \frac{\delta_{\min}}{4LS}\right\}$,

  $$
  \min_{0 \le t < T} \mathbb{E}\|\nabla F(w^t)\|^2 \le \frac{2\Delta_0}{\eta S T} + \eta L \frac{\sigma^2}{N} + \eta^2 L^2 S(S-1)\zeta^2 + \mathcal{O}\!\left(\frac{\eta^2 L^2 S^2 (1 - \delta_{\min})}{\delta_{\min}^2}\left(\sigma^2 + \zeta^2\right)\right)
  $$

  Setting $\eta = \Theta(1/\sqrt{T})$ yields $\mathcal{O}(1/\sqrt{T})$ convergence, with compression distortion entering only at second order $\mathcal{O}(1/T)$ via error feedback. *(Partial participation and `no_update` dropouts are evaluated empirically.)*

---

## 7. Physically Consistent Hardware, Radio, Datasets & Models

### 7.1 Hardware Tiers (60% Tier 1 / 30% Tier 2 / 10% Tier 3) & Physical Profiling

All clients train the **same $\le 25\text{k}$-parameter model** (\~100 KB FP32) with standardized **`local_steps_S = 15`** and **`batch_size = 32`**:

* **Tier 1 (60%) — ESP32-S3 (8 MB PSRAM, 512 KB SRAM):** 50 MFLOP/s effective compute, 0.5 W active power, $E_{\max,1} = 3.0\text{ J}$.
* **Tier 2 (30%) — Raspberry Pi Zero 2 W (512 MB RAM):** 1.5 GFLOP/s effective compute, 1.2 W active power, $E_{\max,2} = 8.0\text{ J}$.
* **Tier 3 (10%) — Jetson-Class Gateway (8 GB RAM):** 10 GFLOP/s effective compute, 8.0 W active power, $E_{\max,3} = 25.0\text{ J}$.
* **Mandatory Physical Benchmark:** Profile actual Python/C++ controller + Top-$k$ + quantizer + bit-packing latency (ms) and peak RSS memory (MB) on a real edge SBC (Raspberry Pi Zero 2 W or Jetson) so hardware feasibility is empirically verified rather than purely assumed.

### 7.2 Radio Profiles & Fading Trace Model

Log-normal shadowing + Rayleigh/Rician small-scale fading updated every 100 ms, evaluated at median uplink rates of **100 kbps** (NB-IoT / poor LTE-M), **500 kbps** (LTE-M / mid Wi-Fi HaLow), and **2 Mbps** (Wi-Fi HaLow MCS 9):

* **NB-IoT:** 20–144 kbps, 23 dBm, $T^{\text{access}} = 0.05\text{ s}$.
* **LTE-M:** 100–500 kbps, 23 dBm, $T^{\text{access}} = 0.02\text{ s}$.
* **Wi-Fi HaLow:** 150 kbps–2 Mbps, 17 dBm, $T^{\text{access}} = 0.01\text{ s}$.

### 7.3 Leakage-Free Datasets & Two-Track Evaluation

* **UCI-HAR (CC BY 4.0):** 30 subjects $\rightarrow$ **21 train / 4 val / 5 test** disjoint subjects; 561 features, 6 classes; 2-block 1D-CNN ($\le 25\text{k}$ params, \~0.20 MFLOPs/sample); metric: **Accuracy**.
* **WISDM v2.0 (UCI ID 507, CC BY 4.0):** Smartphone-only (`WISDM-P`), 6 channels (3-axis accel + 3-axis gyro @ 20 Hz), 200-sample (10 s) windows with 100-sample (50%) stride, windowed *after* subject split; 51 subjects $\rightarrow$ **35 train / 8 val / 8 test** disjoint subjects; 18 classes; 2-block 1D-CNN ($\le 25\text{k}$ params); metric: **Accuracy** (+ Macro-F1).
* **Edge-IIoTset (CC BY 4.0):** 61 selected features, 15 classes (14 attacks + normal). **Pre-split inspection rule:** Check whether `frame.time` or device/IP session IDs exist in the downloaded CSV; if the preprocessed CSV is sorted by `Attack_type` without timestamps, construct **15 disjoint stratified capture chunks** (2,000 flows each $\rightarrow$ **10 train / 2 val / 3 test** chunks, never slicing single-class label blocks); MLP `61 -> 128 -> 64 -> 15` ($\le 25\text{k}$ params, \~0.05 MFLOPs/sample); metric: **Macro-F1** (+ per-class recall).
* **Track A (Natural Partitions, Training Clients Only):** UCI-HAR ($N_{\text{train}}=21, K=7$), WISDM-P ($N_{\text{train}}=35, K=12$), Edge-IIoTset ($N_{\text{train}}=10, K=5$).
* **Track B (Scalability & Skew):** $N_{\text{train}}=100, K=20$ across all three datasets by sharding *only* the held-in training subjects/chunks under Dirichlet $\alpha \in \{0.1, 0.5\}$ ($\ge 2$ samples/class/client where feasible, logging missing-class rates).
* **Relative Frozen Target Score ($\tau_{d,\alpha}$):** Computed per track/partition from 5-seed uncompressed FedAvg average score $A_{d,\alpha}^{\text{ref}}$ over rounds 191–200: $\tau_{d,\alpha} = \lfloor A_{d,\alpha}^{\text{ref}} - 1.0 \rfloor_{0.1}$ (Accuracy) or $A_{d,\alpha}^{\text{ref}} - 0.02$ (Macro-F1), requiring two consecutive smoothed evaluations (EMA $\rho = 0.7$) $\ge \tau_{d,\alpha}$.

---

## 8. Metrics, Right-Censoring, Pilot Gates & 8-Page Budget

* **`sim_*` vs. `host_*` Separation:** Keep simulated IoT network/compute metrics (`sim_comp_time_s`, `sim_tx_time_s`, `sim_energy_j`, `sim_tx_bytes`, `sim_deadline_miss`) strictly separate from host Flower execution metrics (`host_round_wall_clock_s`, `host_controller_time_ms`, `host_topk_time_ms`).
* **Right-Censoring Protocol:** Never impute fake numbers or drop seeds that fail to reach $\tau_{d,\alpha}$. Log `reached_target=False`, `censored_at_round`, `censored_at_bytes`, `best_score`, and `gap_to_target`; report `"not reached"` with budget lower bounds and median/IQR across 5 seeds.
* **Immediate Execution Gate (Step 0 — Before Full Sweeps):**
  1. Download all three datasets and verify exact columns, class distributions, and subject/chunk splits.
  2. Run **uncompressed FedAvg (50 rounds, 1 seed)** on each dataset to verify that the $\le 25\text{k}$-parameter models converge cleanly.
  3. Run the 6 pilot pass/fail gates ($\ge 10\%$ byte reduction or $\ge 2\text{ pp}$ miss-rate drop; beats no-EF ablation; controller $< 1\text{ ms}$; contraction guard triggers $< 5\%$; 3-seed variance $< 2\text{ pp}$; baseline deadline misses calibrated to **15%–35%**).
* **8-Page IEEE IoT-J Layout ($\le 28\text{–}30$ References, \~0.6-Page Slack):**
  * **P.1:** Title, 150–250 word single-paragraph abstract (4 moves: problem, gap, method, result; no citations/math), Intro start, Fig. 1 (system overview).
  * **P.2:** Intro end, Related Work + Table I (2024–2026 comparison), System Model start.
  * **P.3:** Delay, energy, wire-bit payload equations + Table II (hardware & radio tiers).
  * **P.4:** Exact-distortion joint $(k_i, b_i)$ controller, Algorithm 1 ($\le 12$ lines), Fig. 2 (controller flowchart).
  * **P.5:** Convergence assumptions, Theorem 1, 5-step proof outline; Experimental Setup start.
  * **P.6:** Datasets/baselines, Table III, combined 2-panel Fig. 3 (convergence + bytes-to-target).
  * **P.7:** Ablation Table IV (no-EF, fixed vs. adaptive, SNR threshold on/off, staleness decay, index vs. bitmask, 10%/30% dropout, $\alpha=0.1$ vs. $0.5$), Fig. 4 (deadline-miss vs. $T_{\max}$), real SBC overhead table, Limitations start.
  * **P.8:** Limitations end, Conclusion, Acknowledgments (with AI disclosure per IEEE PSPB Sec. 8.2.1.B.10 if applicable), References ($\le 30$ entries).

---

## 9. Final Audit-Hardened `config.yaml` (Spec v3.0)

```yaml
project:
  name: HeteroComp-FL
  spec_version: v3.0
  framework: flwr==1.45.0
  torch_dtype: float32
  deterministic: true

seeds: [13, 29, 47, 71, 101]

paths:
  data_root: ./data
  split_root: ./splits
  run_root: ./runs
  checkpoint_root: ./checkpoints

datasets:
  uci_har:
    version: UCI-HAR
    license: CC-BY-4.0
    total_subjects: 30
    train_subjects: 21
    val_subjects: 4
    test_subjects: 5
    num_clients_train_natural: 21
    clients_per_round_natural: 7
    num_classes: 6
    input_shape: [561]
    split: subject_wise
    normalization: train_only
    target_metric: accuracy

  wisdm:
    version: WISDM-v2.0-UCI-507
    license: CC-BY-4.0
    sensor: smartphone_only
    channels: 6
    sampling_hz: 20
    window_samples: 200
    stride_samples: 100
    total_subjects: 51
    train_subjects: 35
    val_subjects: 8
    test_subjects: 8
    num_clients_train_natural: 35
    clients_per_round_natural: 12
    num_classes: 18
    split: subject_wise
    normalization: train_only
    target_metric: accuracy

  edge_iiot:
    version: Edge-IIoTset
    license: CC-BY-4.0
    num_features: 61
    num_classes: 15
    train_blocks: 10
    val_blocks: 2
    test_blocks: 3
    num_clients_train_natural: 10
    clients_per_round_natural: 5
    split: stratified_session_chunks
    session_block_size: 2000
    timestamp_column: frame.time
    normalization: train_only
    target_metric: macro_f1

partitions:
  track_a:
    mode: natural
  track_b:
    mode: dirichlet
    num_clients_train: 100
    clients_per_round: 20
    alphas: [0.1, 0.5]
    min_samples_per_class_per_client: 2

models:
  uci_har:
    arch: cnn1d_two_block
    params_max: 25000
    flops_per_sample_mflops: 0.20
  wisdm:
    arch: cnn1d_two_block
    params_max: 25000
    flops_per_sample_mflops: 0.20
  edge_iiot:
    arch: mlp_61_128_64
    params_max: 25000
    flops_per_sample_mflops: 0.05

federated:
  server_rounds: 200
  local_steps_S: 15
  batch_size: 32
  optimizer: sgd
  momentum: 0.9
  weight_decay: 0.0005
  lr_grid: [0.01, 0.05, 0.1]
  client_sampling: uniform_without_replacement
  evaluation_every_rounds: 1
  target_ema_rho: 0.7
  target_consecutive_evals: 2
  ref_window_rounds: 10

compression:
  selection_mode: exact_empirical_mse
  bit_set: [2, 4, 8]
  delta_min: 0.05
  sparse_scalar_guard: true
  scalar_guard_clamp: [0.0, 1.0]
  use_snr_threshold: false
  snr_lambda: 0.25
  snr_min: 0.01
  snr_max: 100.0
  snr_micro_batches: 4
  snr_ema_rho: 0.9
  warmup_rounds: 5
  clipping_percentile: 99.9
  residual_staleness_decay: 0.9
  residual_norm_cap_multiplier: 5.0
  index_encoding:
    mode: min_index_list_or_bitmask
  header_bytes: 48
  scale_float_bits: 32
  scalar_guard_extra_bits: 32
  retransmission_loss_p: 0.0
  energy_epsilon_j: 0.001

aggregation:
  weighting: active_sample_count
  denominator_epsilon: 1.0e-8
  norm_clip_global: 10.0
  no_update_fallback: previous_model

hardware_tiers:
  tier1_esp32s3:
    device: ESP32-S3
    psram_mb: 8
    sram_kb: 512
    effective_mflops: 50
    active_power_w: 0.5
    max_energy_j: 3.0
  tier2_pi_zero_2w:
    device: Raspberry Pi Zero 2 W
    ram_mb: 512
    effective_mflops: 1500
    active_power_w: 1.2
    max_energy_j: 8.0
  tier3_gateway:
    device: Jetson-class gateway
    ram_gb: 8
    effective_mflops: 10000
    active_power_w: 8.0
    max_energy_j: 25.0

tier_mixture:
  tier1_fraction: 0.60
  tier2_fraction: 0.30
  tier3_fraction: 0.10

radio_profiles:
  nb_iot:
    uplink_kbps: [20, 144]
    tx_power_dbm: 23
    access_delay_s: 0.05
  lte_m:
    uplink_kbps: [100, 500]
    tx_power_dbm: 23
    access_delay_s: 0.02
  wifi_halow:
    uplink_kbps: [150, 2000]
    tx_power_dbm: 17
    access_delay_s: 0.01

deadlines:
  tier1_esp32s3:
    "100kbps": 7.0
    "500kbps": 1.8
    "2mbps": 0.9
  tier2_pi_zero_2w:
    "100kbps": 8.0
    "500kbps": 2.0
    "2mbps": 1.0
  tier3_gateway:
    "100kbps": 8.0
    "500kbps": 2.0
    "2mbps": 1.0
  t_max_definition: uplink_after_local_compute
  include_downlink: false
  include_access_delay: true
  deadline_miss_target_pct: [15, 35]

baselines:
  fedavg: {}
  fedprox:
    mu_grid: [0.001, 0.01, 0.1]
  scaffold:
    control_variate: client
    update_on_no_update: false
  topk:
    use_error_feedback: true
  qsgd:
    bits: 4
    stochastic: true
    use_error_feedback: true
  fedsparq:
    use_error_feedback: true
    disable_fedprox: true
    disable_server_momentum: true
    match_average_bytes: true
  adamc:
    use_resource_scheduler: false
    match_average_bytes: true

metrics:
  primary:
    - bytes_to_target
    - deadline_miss_rate
  secondary:
    - final_score
    - sim_comp_time_s
    - sim_tx_time_s
    - sim_energy_j
    - sim_tx_bytes
    - host_controller_time_ms
    - host_topk_time_ms
    - host_round_wall_clock_s
  censoring:
    report_not_reached: true
    censoring_rate_warn_pct: 20

logging:
  per_client: true
  per_round: true
  save_jsonl: true
  save_tensorboard: true
  log_simulated_and_host_separately: true
```