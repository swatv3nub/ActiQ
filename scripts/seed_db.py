"""Force a database re-seed from the mock datasets in data/.

Usage:
    python scripts/seed_db.py [--date YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from actiq.app_context import build_app_context  # noqa: E402
from actiq.config import get_settings  # noqa: E402
from actiq.db.seed import Seeder  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=None, help="ISO date to seed for")
    args = parser.parse_args()

    settings = get_settings()
    context = build_app_context(settings, ensure_seed=False)
    target = date.fromisoformat(args.date) if args.date else date.today()
    Seeder(context.repo).refresh_date_sensitive(target)
    print(f"Seeded date-sensitive rows for {target}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
