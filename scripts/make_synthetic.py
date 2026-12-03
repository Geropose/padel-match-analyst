"""Write the synthetic matches to ``data/matches/<match_id>/``.

    python scripts/make_synthetic.py

The output is byte-stable (fixed seeds, 4 decimals, LF), so the committed
files can be checked in CI by regenerating them and diffing. The expected
metric values live in ``padel_analyst.synthetic`` (computed from the
schedules), never in these files.
"""

import argparse
import sys
from pathlib import Path

from padel_analyst.schema import save_match
from padel_analyst.synthetic import SYNTHETIC_MATCHES

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "matches")
    args = parser.parse_args(argv)
    for match_id, build in SYNTHETIC_MATCHES.items():
        match = build().match
        save_match(match, args.out / match_id)
        print(f"{match_id}: {match.meta.duration_s:.0f} s, {len(match.events)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
