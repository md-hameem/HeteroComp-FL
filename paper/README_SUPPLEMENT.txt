SUPPLEMENTARY MATERIAL README
IEEE Internet of Things Journal
Manuscript Title: HeteroComp-FL: Deadline-Constrained Mixed-Precision
                  Golomb-Coded Compression for Non-IID Federated IoT
Authors: Mohammad Hamim, Nurul Hakim Asif, Bishal Poudel, and Vaskar Biswas
Corresponding Author: Mohammad Hamim (3820261041@bit.edu.cn)
Repository: https://github.com/md-hameem/HeteroComp-FL

==============================================================================
1. INCLUDED FILES
==============================================================================
- supplement.pdf (compiled from supplement.tex)
    Complete 804-run companion document containing Sections S-I through S-V
    and Tables S-I through S-XXVIII, all generated programmatically from
    committed JSON artifacts under experiments/.
- supplement.tex
    LaTeX source for the supplementary document (IEEEtran journal class).
- tables/supp_s1_protocol_prep.tex
    Tables S-I to S-V (fleet tiers, illustrative radio profiles, 9-method
    executable specs, dataset/leakage audit, frozen fedavg_ref anchors, and
    STC-Best-Val selections).
- tables/supp_s2_cross_regime.tex
    Tables S-VI to S-XVIII (n=5 clustered inference, 4-decimal seed-block
    ledgers with 5-seed STC-2%-Scr rows, LOSO/LODO sensitivity, per-stratum
    tables for main/radios/alpha05/rc_non_iid, 30-run screened control,
    24-row WISDM-W ledger (Leg. Lost% / Leg. Proxy KB include pre-TX skips
    on non-HC baselines), independent synthetic-support channel diagnostic,
    6-regime per-seed Edge-IIoTset B2T with paired stats, and precision mix).
- tables/supp_s3_ablations.tex
    Tables S-XIX to S-XXII (component ablations pooled + per-dataset,
    fixed 9-run heterocomp_clipped_2b control, snapshot replay, and all 9
    seed-level bidirectional INT8 downlink rows per method).
- tables/supp_s4_wire.tex
    Tables S-XXIII to S-XXV (HCP3 28 B TCP envelope & 48 B codec layout,
    15 bit-exact frozen golden vectors, 27 representative sparse supports).
- tables/supp_s5_embedded_hil.tex
    Tables S-XXVI to S-XXVIII (portable C11 core arena & parity checks,
    20-round host-loopback HIL event ledger, pending ESP32-S3-DevKitC-1 N8R8
    silicon benchmark slots).
- ../scripts/generate_supplement_tables.py
    Reproducible Python generator producing tables/supp_*.tex with zero
    hand-typed numbers.

==============================================================================
2. SECTION OVERVIEW
==============================================================================
- Section S-I:   Experimental Protocol, Fleet/Radio Specs, and Leakage Controls
- Section S-II:  Complete Cross-Regime Results and Screened Static Control
- Section S-III: Component Ablations, Clipped 2-Bit Control, and INT8 Downlink
- Section S-IV:  Extended Proposition 1 Proof and HCP3/Golomb-Rice Wire Format
- Section S-V:   Portable C11 Core, 20-Round HIL Ledger, and Pending ESP32-S3 Slots

==============================================================================
3. CONTACT
==============================================================================
Mohammad Hamim (ORCID: 0009-0000-9034-9027)
School of Computer Science and Technology
Beijing Institute of Technology, Beijing, China
E-mail: 3820261041@bit.edu.cn
