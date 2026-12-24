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


def check_min_font_sizes(min_pt: float = 5.5) -> int:
    """Verify body text spans in main.pdf and supplement.pdf render at >= min_pt."""
    print(f"\n=== MIN FONT SIZE AUDIT (>= {min_pt:.1f} pt, excluding superscripts/subscripts) ===")
    violations: list[str] = []
    for fname in ("main.pdf", "supplement.pdf"):
        pdf_path = REPO_ROOT / "paper" / fname
        if not pdf_path.is_file():
            print(f"  WARN: paper/{fname} not found; skipping.")
            continue
        doc = pymupdf.open(str(pdf_path))
        min_seen = 999.0
        min_sample = ""
        file_viols = 0
        for pno, page in enumerate(doc, start=1):
            d = page.get_text("dict")
            for blk in d.get("blocks", []):
                if blk.get("type") != 0:
                    continue
                for line in blk.get("lines", []):
                    for sp in line.get("spans", []):
                        txt = sp.get("text", "").strip()
                        if not txt:
                            continue
                        size = float(sp.get("size", 999.0))
                        flags = int(sp.get("flags", 0))
                        font = str(sp.get("font", ""))
                        # Skip true superscripts (bit 0), TeX 5pt math subscripts, and 1-char punctuation
                        if (flags & 1) and len(txt) <= 2:
                            continue
                        if font.startswith(("CMR5", "CMMI5", "CMSY5", "CMEX5")):
                            continue
                        if txt in {"sim", "cmp", "ref", "pair", "base"} and 4.9 <= size <= 5.05:
                            continue
                        if len(txt) == 1 and not txt.isalnum():
                            continue
                        if size < min_seen:
                            min_seen = size
                            min_sample = f"p{pno}: '{txt[:30]}'"
                        if size < min_pt and len(txt) >= 2:
                            file_viols += 1
                            if len(violations) < 10:
                                violations.append(f"{fname} p{pno} {size:.2f}pt: '{txt[:40]}'")
        print(f"  {fname:15s}: min_seen={min_seen:.2f} pt ({min_sample}) | violations={file_viols}")
    for v in violations:
        print(f"    VIOLATION: {v}")
    return len(violations)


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
    n_font = check_min_font_sizes(5.5)
    if bad_hits or missing_main or missing_supp or n_miss or n_font:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
