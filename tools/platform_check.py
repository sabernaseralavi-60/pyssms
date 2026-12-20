"""Run the test suite on this machine and keep a run record of the result (any platform).

Windows, from the repository root, with the project's environment:

    .venv\\Scripts\\python tools\\platform_check.py
    .venv310\\Scripts\\python tools\\platform_check.py          (Python 3.10)

With ``TRAJFLOW_DATA_HOME`` (or ``PYSSMS_DATA_HOME``) set (for example to the git-ignored
``data_raw``) the opt-in data tests
run too. The record (versions, git revision, test summaries; no data) is written to
``runs_local/platform_check_<platform>_py<version>.json`` (git-ignored) and printed. Nothing in the
repository is changed: pytest runs without its cache and without writing bytecode.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trajflow.provenance import run_record, write_record  # noqa: E402


def _pytest(*args: str) -> dict[str, object]:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", *args]
    out = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    lines = [ln for ln in out.stdout.splitlines() if ln.strip()]
    summary = lines[-1] if lines else out.stderr.strip()[-300:]
    failed = [ln for ln in out.stdout.splitlines() if ln.startswith(("FAILED", "ERROR"))]
    return {"args": list(args), "returncode": out.returncode, "summary": summary, "failed": failed}


def main() -> int:
    results = {"default": _pytest()}
    if os.environ.get("TRAJFLOW_DATA_HOME") or os.environ.get("PYSSMS_DATA_HOME"):
        results["data"] = _pytest("-m", "data", "tests/data")
    rec = run_record(
        config={"check": "platform"}, repo=ROOT, packages=("numpy", "pyyaml", "pytest")
    )
    rec["results"] = results
    rec["line_endings_of_README"] = "CRLF" if b"\r\n" in (ROOT / "README.md").read_bytes() else "LF"
    tag = re.sub(r"[^A-Za-z0-9]+", "", sys.platform) + "_py" + platform.python_version()
    out = write_record(rec, ROOT / "runs_local" / f"platform_check_{tag}.json", overwrite=True)
    print(json.dumps(results, indent=1))
    print(f"record: {out}")
    return 0 if all(r["returncode"] == 0 for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
