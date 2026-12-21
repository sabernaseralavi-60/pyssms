"""Build a manuscript from its configuration (``trajflow.experiments.Article``).

    python tools/build_article.py papers/softwarex_update/article.yaml

The configuration's folder is put on ``sys.path`` so that its fact providers can be named
``"module:function"``. Writes the manuscript, ``facts.json`` and ``check.json`` beside it and
exits with 1 when a journal limit is exceeded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trajflow.experiments import Article  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    path = Path(argv[1]).resolve()
    sys.path.insert(0, str(path.parent))
    built = Article.from_yaml(path).build()
    print(json.dumps({"check": built.check.describe(), "unused_facts": built.rendered.unused,
                      "files": built.files}, indent=1))
    return 0 if built.check.ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
