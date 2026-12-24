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
    and Tables S-I through S-XIX, all generated programmatically from
    committed JSON artifacts under experiments/.
- supplement.tex
    LaTeX source for the supplementary document (IEEEtran journal class).
- tables/supp_s1_protocol_prep.tex
    Tables S-I to S-III (fleet tiers, radio profiles, hyperparameters,
    dataset/leakage audit, centralized ceilings, prep_val anchors & frozen
    STC-Best-Val selections).
- tables/supp_s2_cross_regime.tex
    Tables S-IV to S-IX (n=5 clustered inference, LOSO/LODO sensitivity,
    complete per-stratum tables for main/radios/alpha05/rc_non_iid,
    30-run screened STC-2% control, 24-row WISDM-W ledger, precision mix).
- tables/supp_s3_ablations.tex
    Tables S-X to S-XIII (component ablations pooled + per-dataset,
    fixed 9-run heterocomp_clipped_2b control, snapshot replay, bidirectional
    INT8 downlink summary).
- tables/supp_s4_wire.tex
    Tables S-XIV to S-XVI (HCP3 28 B TCP envelope & 48 B codec layout,
    15 bit-exact frozen golden vectors, 27 representative sparse supports).
- tables/supp_s5_embedded_hil.tex
    Tables S-XVII to S-XIX (portable C11 core arena & parity checks,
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
Mohammad Hamim (ORCID: 0000-0002-2503-4202)
School of Computer Science and Technology
Beijing Institute of Technology, Beijing, China
E-mail: 3820261041@bit.edu.cn
