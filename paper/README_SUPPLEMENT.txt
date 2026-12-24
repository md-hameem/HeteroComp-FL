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
    Companion supplementary document containing Sections S-I through S-IV,
    all generated programmatically from committed JSON artifacts under
    experiments/.
- supplement.tex
    LaTeX source for the supplementary document (IEEEtran journal class).
- tables/supp_s1_clustered_sensitivity.tex
    Tables S-I.1 to S-I.4 (primary n=5 seed-block clustered inference,
    LOSO/LODO sensitivity, centralized validation ceilings, online precision
    escalation).
- tables/supp_s1_per_stratum.tex
    Table S-I.5 (per-stratum summary across all 90 cells).
- tables/supp_s2_ablations_int8.tex
    Tables S-II.1 to S-II.4 (9-pair component ablations, fixed 9-run
    heterocomp_clipped_2b control, identical-residual snapshot replay,
    bidirectional INT8 downlink summary).
- tables/supp_s3_wire_codec.tex
    Tables S-III.1 and S-III.2 (15 bit-exact frozen golden vectors and
    representative Golomb-Rice sparse support savings).
- tables/supp_s4_wisdm_ledger.tex
    Table S-IV.1 (complete 24-row WISDM-W delivered-update and modeled
    cutoff-waste ledger).
- ../scripts/generate_supplement_tables.py
    Reproducible Python generator script producing tables/supp_*.tex from
    experiments/*.json with zero hand-typed numbers.

==============================================================================
2. SECTION OVERVIEW
==============================================================================
- Section S-I:   Extended Protocol v7 results, n=5 seed-block clustered
                 inference (Holm-Bonferroni corrected), LOSO/LODO sensitivity,
                 centralized validation ceilings, and per-stratum summary.
- Section S-II:  Complete component ablations, fixed heterocomp_clipped_2b
                 control (with snapshot replay), and bidirectional INT8
                 downlink results.
- Section S-III: Extended proof of Proposition 1 (including Top-k truncation
                 decomposition), HCP3 28 B TCP envelope layout, 15 frozen
                 golden codec vectors, and representative sparse support
                 overhead savings.
- Section S-IV:  Full 24-row WISDM-W reliability/waste ledger and reserved
                 [pending] slots for physical ESP32-S3-DevKitC-1 N8R8
                 idf.py size-components and live HIL transcripts.

==============================================================================
3. CONTACT
==============================================================================
Mohammad Hamim (ORCID: 0009-0000-9034-9027)
School of Computer Science and Technology
Beijing Institute of Technology, Beijing, China
E-mail: 3820261041@bit.edu.cn
