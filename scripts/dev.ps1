param(
    [ValidateSet("test", "lint", "check", "step0")]
    [string]$Task = "test"
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = Join-Path $PSScriptRoot "..\src"

switch ($Task) {
    "test" {
        python -m unittest discover -s tests -v
    }
    "lint" {
        ruff check src tests scripts
    }
    "check" {
        ruff check src tests scripts
        python -m unittest discover -s tests -v
    }
    "step0" {
        python scripts/run_step0.py --config configs/step0_sanity.yaml
    }
}
