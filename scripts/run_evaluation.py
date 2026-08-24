"""Run the evaluation suite and (re)write docs/EVALUATION.md.

Usage:
    python scripts/run_evaluation.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_evaluation.py", "-q"],
        cwd=ROOT,
    )
    report = ROOT / "docs" / "EVALUATION.md"
    print()
    if result.returncode == 0:
        print(f"PASS — metrics written to {report}")
    else:
        print("FAIL — see pytest output above.")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
