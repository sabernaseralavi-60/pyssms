"""Run records: what produced a result (versions, code revision, settings, data identifiers).

A *run record* is a small JSON-serialisable dictionary written next to the outputs of an
analysis, so that a number in a paper can be traced to the code, the settings and the data that
produced it. It holds **identifiers of the data, never the data**: file names, sizes, modification
times and optional SHA-256 digests (:func:`file_fingerprint`), and whatever data-set and recording
names the caller passes. Paths are reduced to file names, so a record does not reveal the layout
of the machine it was made on.

What a record does not do: it does not set random seeds (pass the seed you used; seeding is the
caller's explicit choice), and it does not promise bit-identical reruns. Results can differ across
platforms, NumPy builds and thread counts; the record says which ones were used.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

__all__ = ["DEFAULT_PACKAGES", "file_fingerprint", "run_record", "write_record"]

#: Distributions whose installed versions a record lists by default (``None`` if absent).
DEFAULT_PACKAGES: tuple[str, ...] = ("numpy", "pyyaml", "scipy", "matplotlib")
RECORD_VERSION = 1


def _git(repo: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=20, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _git_state(repo: str | Path) -> dict[str, Any]:
    rev = _git(Path(repo), "rev-parse", "HEAD")
    if rev is None:
        return {"available": False}
    status = _git(Path(repo), "status", "--porcelain", "--untracked-files=no")
    return {"available": True, "revision": rev, "dirty": None if status is None else bool(status)}


def _version(dist: str) -> str | None:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def run_record(
    config: Mapping[str, Any] | None = None,
    seed: int | None = None,
    data: Mapping[str, Any] | None = None,
    packages: Sequence[str] = DEFAULT_PACKAGES,
    repo: str | Path | None = None,
    note: str = "",
) -> dict[str, Any]:
    """Describe the environment, code revision, settings and data of one run.

    Args:
        config: Settings of the run (parameters, thresholds, horizons, split rules, ...). Must be
            JSON-serialisable.
        seed: Random seed the caller used, if any (recorded, not applied).
        data: Data identifiers (data-set names, recording ids, :func:`file_fingerprint` results).
            Must be JSON-serialisable. Never put data rows here.
        packages: Distributions whose versions are recorded.
        repo: A git working tree whose revision and dirty flag (tracked files only) are recorded;
            ``None`` skips git.
        note: Free text.

    Returns:
        The record (a plain dictionary).

    Raises:
        TypeError: If ``config`` or ``data`` cannot be written as JSON.
    """
    from trajflow import __version__

    for label, obj in (("config", config), ("data", data)):
        try:
            json.dumps(obj, allow_nan=True)
        except (TypeError, ValueError) as err:
            raise TypeError(f"{label} is not JSON-serialisable: {err}") from None
    rec: dict[str, Any] = {
        "record_version": RECORD_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trajflow": __version__,
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "byteorder": sys.byteorder,
        "packages": {p: _version(p) for p in packages},
        "seed": seed,
        "config": dict(config or {}),
        "data": dict(data or {}),
        "note": note,
    }
    if repo is not None:
        rec["git"] = _git_state(repo)
    return rec


def file_fingerprint(path: str | Path, sha256: bool = False) -> dict[str, Any]:
    """Identify a file without copying it: name, size, modification time, optional SHA-256.

    Args:
        path: The file.
        sha256: Also compute the SHA-256 digest (reads the whole file once).

    Returns:
        ``{"name", "bytes", "mtime_utc"[, "sha256"]}``; the directory is not recorded.
    """
    p = Path(path)
    st = p.stat()
    mtime = datetime.fromtimestamp(st.st_mtime, timezone.utc)
    out: dict[str, Any] = {
        "name": p.name,
        "bytes": st.st_size,
        "mtime_utc": mtime.isoformat(timespec="seconds"),
    }
    if sha256:
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        out["sha256"] = h.hexdigest()
    return out


def write_record(record: Mapping[str, Any], path: str | Path, overwrite: bool = False) -> Path:
    """Write ``record`` as indented JSON (keys sorted); refuses to replace a file by default.

    Args:
        record: A record from :func:`run_record` (possibly with results added).
        path: Output file; its folder is created if needed.
        overwrite: Replace an existing file.

    Returns:
        The path written.

    Raises:
        FileExistsError: If ``path`` exists and ``overwrite`` is false.
    """
    p = Path(path)
    if p.exists() and not overwrite:
        raise FileExistsError(f"{p} exists; pass overwrite=True to replace it")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return p
