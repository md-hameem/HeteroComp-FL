"""Programmatic verification of paper numbers, ORCIDs, and Main -> Supplement Table S-* cross-refs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pymupdf

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = REPO_ROOT / "experiments"


def _load(name: str) -> Any:
    return json.loads((EXP_DIR / name).read_text(encoding="utf-8"))


def check_supplement_xrefs() -> int:
    """Verify every 'Supplement Table~S-*' reference in main.tex exists in supplement.pdf."""
    pdf_path = REPO_ROOT / "paper" / "supplement.pdf"
    if not pdf_path.is_file():
        print("WARN: paper/supplement.pdf not found; skipping cross-ref audit.")
        return 0
    doc = pymupdf.open(str(pdf_path))
    found: set[str] = set()
    for p in doc:
        for m in re.finditer(r"TABLE\s+(S-[IVXLC]+)\b", p.get_text("text")):
            found.add(m.group(1))
    main_tex = (REPO_ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    refs = sorted(set(re.findall(r"S-[IVXLC]+", main_tex)))
    # Filter section refs S-I..S-V if used as Supplement Section~S-*
    sec_only = set(re.findall(r"Supplement Section~?(S-[IVXLC]+)", main_tex))
    table_refs: list[str] = []
    for m in re.finditer(r"Supplement Table[s]?~?(S-[IVXLC]+)(?:--?(S-[IVXLC]+))?", main_tex):
        table_refs.append(m.group(1))
        if m.group(2):
            table_refs.append(m.group(2))
    missing = sorted({r for r in table_refs if r not in found})
    print("=== SUPP TABLE CROSS-REF AUDIT ===")
    print(f"  Compiled TABLE S-* count : {len(found)} (max {sorted(found)[-1] if found else 'none'})")
    print(f"  Main Table S-* pointers  : {sorted(set(table_refs))}")
    print(f"  Section S-* pointers     : {sorted(sec_only)}")
    print(f"  Missing/invalid refs     : {missing} (total unique S-* tokens: {len(refs)})")
    return len(missing)


def main() -> None:
    ms = _load("p2_master_summary.json")
    print("=== 1. ORCID CHECK (forbid deprecated Hamim ORCID; require all 4 confirmed ORCIDs) ===")
    bad_hits: list[str] = []
    forbidden_orcid = "0000-0002" + "-2503" + "-4202"
    forbidden_tail = "2503" + "-4202"
    for p in REPO_ROOT.rglob("*"):
        if ".git" in p.parts or ".venv" in p.parts or p.suffix in {".pdf", ".png", ".gz", ".zip", ".pyc"}:
            continue
        if p.name == "verify_paper_numbers.py":
            continue
        if p.is_file():
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if forbidden_orcid in txt or forbidden_tail in txt:
                bad_hits.append(str(p.relative_to(REPO_ROOT)))
    print(f"bad_orcid_hits: {len(bad_hits)} {bad_hits}")
    required_orcids = (
        "0009-0000-9034-9027",
        "0009-0000-8415-0716",
        "0009-0008-5169-9604",
        "0009-0007-7881-5663",
    )
    main_tex = (REPO_ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    supp_tex = (REPO_ROOT / "paper" / "supplement.tex").read_text(encoding="utf-8")
    missing_main = [o for o in required_orcids if o not in main_tex]
    missing_supp = [o for o in required_orcids if o not in supp_tex]
    print(f"missing_required_orcids: main={missing_main}, supplement={missing_supp}")

    print("\n=== 2. CLUSTERED n=5 PRIMARY INFERENCE (Holm-Bonferroni) ===")
    for row in ms["grand_90_cell_pairwise_clustered"]:
        mv = row["matched_val"]
        ft = row["final_test"]
        print(
            f"{row['baseline']:20s} n={row['n_cells']:2d} | "
            f"MB={mv['mean_diff']*100:+6.2f}±{mv['sd']*100:.2f}pp (holm={mv['holm_p_value']:.3e}) | "
            f"Test={ft['mean_diff']*100:+6.2f}±{ft['sd']*100:.2f}pp (holm={ft['holm_p_value']:.3e})"
        )

    n_miss = check_supplement_xrefs()
    if bad_hits or missing_main or missing_supp or n_miss:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
