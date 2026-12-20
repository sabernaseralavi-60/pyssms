"""No licensed data may be tracked by git (MAP: research integrity and file-system safety).

Runs only inside a git checkout (skipped for an installed package or an sdist). The raw data,
caches and per-recording run files live in git-ignored folders; this test fails if any of them, or
any tabular/archive file outside the short allow-list, is tracked, so that a forced ``git add``
or a changed ignore rule is caught in CI before it is pushed.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_DIRS = ("data_raw/", "local_data/", "runs_local/", "figures_local/", "lit/")
FORBIDDEN_PARTS = ("_pyssms_cache/",)
DATA_SUFFIXES = {
    ".csv", ".tsv", ".parquet", ".feather", ".arrow", ".zip", ".rar", ".7z", ".gz", ".npz",
    ".npy", ".h5", ".hdf5", ".pkl", ".pickle", ".sas7bdat", ".xpt", ".dbf", ".rdata", ".rds",
    ".mp4", ".avi", ".mov", ".txt.gz",
}  # fmt: skip
ALLOWED = {
    "src/trajflow/data/conflict_bank_ngsim.npz",  # NGSIM-derived, FHWA licence shipped beside it
}
MAX_BYTES = 5_000_000


def _tracked() -> list[str]:
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=False, timeout=60
    )
    if out.returncode != 0:
        pytest.skip(f"git ls-files failed: {out.stderr.strip()}")
    return [p for p in out.stdout.splitlines() if p]


def test_no_data_folders_tracked():
    bad = [
        p
        for p in _tracked()
        if p.startswith(FORBIDDEN_DIRS) or any(s in p for s in FORBIDDEN_PARTS)
    ]  # fmt: skip
    assert not bad, f"licensed-data folders are tracked: {bad[:10]}"


def test_no_data_files_tracked():
    bad = [
        p for p in _tracked()
        if p not in ALLOWED and any(p.lower().endswith(s) for s in DATA_SUFFIXES)
    ]  # fmt: skip
    assert not bad, f"tracked tabular/archive files (allow only after a licence check): {bad[:10]}"


def test_no_large_files_tracked():
    big = []
    for p in _tracked():
        f = ROOT / p
        if p not in ALLOWED and f.is_file() and f.stat().st_size > MAX_BYTES:
            big.append(p)
    assert not big, f"files over {MAX_BYTES} bytes are tracked: {big}"
