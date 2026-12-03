"""The committed synthetic data is exactly what the generator writes today."""

import runpy
from pathlib import Path

import pytest

from padel_analyst.synthetic import SYNTHETIC_MATCHES

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("matches")
    main = runpy.run_path(str(ROOT / "scripts" / "make_synthetic.py"))["main"]
    assert main(["--out", str(out)]) == 0
    return out


@pytest.mark.parametrize("match_id", sorted(SYNTHETIC_MATCHES))
@pytest.mark.parametrize("name", ["events.csv", "match.json"])
def test_committed_files_match_the_generator(regenerated: Path, match_id: str, name: str) -> None:
    committed = ROOT / "data" / "matches" / match_id / name
    assert committed.read_bytes() == (regenerated / match_id / name).read_bytes()
