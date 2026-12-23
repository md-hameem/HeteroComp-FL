"""Compile and run the zero-malloc C11 golden parity harness on the host."""

from __future__ import annotations

import math
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
CSRC_DIR = ROOT_DIR / "csrc"
INCLUDE_DIR = CSRC_DIR / "include"
SRC_DIR = CSRC_DIR / "src"
HARNESS = CSRC_DIR / "tests" / "test_golden_parity.c"
GOLDEN_DIR = ROOT_DIR / "tests" / "golden"

CORE_SOURCES = (
    "hc_arena.c",
    "hc_codec.c",
    "hc_wire.c",
    "hc_controller.c",
    "hc_mlp.c",
)

GNU_FLAGS = (
    "-std=c11",
    "-O2",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-fno-fast-math",
    "-ffp-contract=off",
)
MSVC_FLAGS = ("/nologo", "/std:c11", "/O2", "/W4", "/WX", "/fp:precise")

INTERNAL_ARENA_BYTES = 180 * 1024
PSRAM_ARENA_BYTES = 3_833_904

FORBIDDEN_ALLOC = re.compile(
    r"\b(?:malloc|calloc|realloc|free|aligned_alloc|posix_memalign|memalign|"
    r"valloc|pvalloc|alloca|strdup|strndup|HeapAlloc|pvPortMalloc)\b"
)


def _compiler_argv() -> list[str]:
    cc_env = os.environ.get("CC", "").strip()
    if cc_env:
        parts = shlex.split(cc_env, posix=os.name != "nt")
        if parts:
            return parts
    for name in ("gcc", "clang", "cc", "x86_64-w64-mingw32-gcc", "cl"):
        located = shutil.which(name)
        if located:
            return [located]
    if os.name == "nt":
        fallback = Path("C:/Strawberry/c/bin/gcc.exe")
        if fallback.is_file():
            return [str(fallback)]
    pytest.fail(
        "No C11 compiler found (set CC or install gcc/clang/MSVC) for C11 parity verification"
    )


def _compile_harness(tmp_path: Path) -> Path:
    cc_argv = _compiler_argv()
    exe_name = "hc_parity.exe" if os.name == "nt" else "hc_parity"
    exe_path = tmp_path / exe_name
    sources = [str(SRC_DIR / name) for name in CORE_SOURCES]
    driver = Path(cc_argv[0]).name.lower()
    if driver in {"cl", "cl.exe"}:
        command = [
            *cc_argv,
            *MSVC_FLAGS,
            f"/I{INCLUDE_DIR}",
            *sources,
            str(HARNESS),
            f"/Fe:{exe_path}",
        ]
    else:
        command = [
            *cc_argv,
            *GNU_FLAGS,
            f"-I{INCLUDE_DIR}",
            *sources,
            str(HARNESS),
            "-o",
            str(exe_path),
            "-lm",
        ]
    try:
        proc = subprocess.run(
            command,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            timeout=180,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        pytest.fail(f"C11 parity compilation could not run: {exc}")
    if proc.returncode != 0:
        pytest.fail(
            "C11 parity compilation failed\n"
            f"command: {' '.join(command)}\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}"
        )
    if not exe_path.is_file():
        pytest.fail(f"C11 parity compiler did not produce executable {exe_path}")
    return exe_path


def _read_tsv(path: Path) -> list[list[str]]:
    rows: list[list[str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.strip():
            rows.append(raw.split("\t"))
    return rows


def test_golden_manifests_cover_stage_p1_matrix() -> None:
    codec_rows = _read_tsv(GOLDEN_DIR / "c11_codec_manifest.tsv")
    assert len(codec_rows) == 15
    assert all(len(row) == 32 for row in codec_rows)
    assert {int(row[2]) for row in codec_rows} == {11218, 15247, 19238}
    assert {row[15] for row in codec_rows} == {
        "dense_1b",
        "dense_2b",
        "sp_1b",
        "sp_2b",
        "sp_4b",
        "no_update",
    }
    assert {int(row[17]) for row in codec_rows} == {0, 1, 2, 4}
    assert {int(row[23]) for row in codec_rows if int(row[23]) != 0} == {1, 3, 4}
    assert {int(row[24]) for row in codec_rows} == {1, 2}

    malformed_rows = _read_tsv(GOLDEN_DIR / "c11_malformed_manifest.tsv")
    assert len(malformed_rows) == 4
    assert all(len(row) == 5 for row in malformed_rows)
    assert {row[1] for row in malformed_rows} == {
        "truncated_header",
        "truncated_payload",
        "nonzero_padding",
        "bad_crc",
    }
    for row in malformed_rows:
        fixture = GOLDEN_DIR / row[2]
        assert fixture.is_file()
        assert fixture.stat().st_size == int(row[4])

    mlp_rows = _read_tsv(GOLDEN_DIR / "c11_mlp_manifest.tsv")
    assert len(mlp_rows) == 2
    assert all(len(row) == 17 for row in mlp_rows)
    dims = {
        row[0]: (int(row[2]), int(row[3]), int(row[4]), int(row[5]), int(row[6]), int(row[7]))
        for row in mlp_rows
    }
    assert dims == {
        "uci_har": (561, 32, 32, 6, 32, 19238),
        "edge_iiot": (46, 128, 64, 15, 32, 15247),
    }


def test_c11_core_sources_do_not_use_heap_allocation() -> None:
    files = sorted((*SRC_DIR.glob("*.c"), *INCLUDE_DIR.glob("*.h")))
    assert all((SRC_DIR / name).is_file() for name in CORE_SOURCES)
    assert files
    violations: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        for match in FORBIDDEN_ALLOC.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            violations.append(f"{path.relative_to(ROOT_DIR)}:{line}:{match.group(0)}")
    assert not violations, "heap allocation symbols in C11 core: " + ", ".join(violations)


def test_c11_host_golden_parity(tmp_path: Path) -> None:
    exe_path = _compile_harness(tmp_path)
    try:
        proc = subprocess.run(
            [str(exe_path), str(GOLDEN_DIR)],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            timeout=180,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        pytest.fail(f"C11 parity binary could not run: {exc}")
    if proc.returncode != 0:
        pytest.fail(
            f"C11 parity binary exited with {proc.returncode}\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}"
        )

    lines = proc.stdout.splitlines()
    if not lines or lines[0] != "C11_PARITY_BEGIN" or lines[-1] != "C11_PARITY_PASS":
        pytest.fail(f"missing C11 parity markers\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    if "C11_PARITY_FAIL" in proc.stdout or proc.stderr.strip():
        pytest.fail(f"C11 parity reported failures\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")

    metrics: dict[str, str] = {}
    for line in lines[1:-1]:
        if "=" in line:
            key, value = line.split("=", 1)
            metrics[key] = value

    assert metrics.get("compiler", "unknown") != "unknown"
    assert metrics["codec_vectors_total"] == "15"
    assert metrics["codec_vectors_bit_exact"] == "15"
    assert metrics["malformed_total"] == "4"
    assert metrics["malformed_rejected"] == "4"
    assert metrics["mlp_models_total"] == "2"
    assert metrics["mlp_models_passed"] == "2"
    assert metrics["replay_cache_checks"] == "pass"
    assert metrics["ef_commit_checks"] == "pass"
    assert metrics["replay_ef_checks"] == "2"

    assert metrics["arena_internal_budget_bytes"] == str(INTERNAL_ARENA_BYTES)
    internal_peak = int(metrics["arena_internal_peak_bytes"])
    assert 0 < internal_peak <= INTERNAL_ARENA_BYTES
    assert metrics["arena_psram_budget_bytes"] == str(PSRAM_ARENA_BYTES)
    assert int(metrics["arena_psram_peak_bytes"]) == PSRAM_ARENA_BYTES

    for dataset in ("uci_har", "edge_iiot"):
        for metric in (
            "loss_abs_err",
            "loss_rel_err",
            "grad_max_abs_err",
            "grad_max_rel_err",
            "w_next_max_abs_err",
            "w_next_max_rel_err",
        ):
            value = float(metrics[f"mlp.{dataset}.{metric}"])
            assert math.isfinite(value) and value >= 0.0
