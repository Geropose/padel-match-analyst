"""RESULTS.md and the README results block are generated from committed runs, never typed."""

from pathlib import Path

from evals import report

ROOT = Path(__file__).resolve().parents[1]
CITED = {*report.TEST_RUNS.values(), *report.DEV_RUNS.values()}


def test_cell_formats_k_n_and_the_wilson_interval() -> None:
    assert report.cell({"k": 9, "n": 10, "rate": 0.9, "ci95": [0.5958, 0.9821]}) == (
        "9/10 [60%, 98%]"
    )
    assert report.cell({"k": 0, "n": 0, "rate": None, "ci95": [0.0, 1.0]}) == "-"


def test_every_cited_run_is_committed_and_nothing_else() -> None:
    lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    exceptions = {line.strip("!/").split("/")[-1] for line in lines if line.startswith("!evals/")}
    assert exceptions == CITED
    for run_id in CITED:
        assert (report.RUNS_DIR / run_id / "summary.json").is_file()


def test_render_cites_every_run_and_lists_the_agent_misses() -> None:
    text = report.render()
    assert text.startswith(report.START) and text.endswith(report.END)
    assert all(f"`{run_id}`" in text for run_id in CITED)
    misses = text.split("every question the agent missed")[1].split("###")[0]
    assert "q-quant-018" in misses and "clarify player" in misses
    assert "q-quant-003" not in misses  # answered correctly


def test_update_replaces_only_the_generated_section(tmp_path: Path) -> None:
    path = tmp_path / "RESULTS.md"
    path.write_text(f"# Hand-written\n\n{report.START}\nstale\n{report.END}\n\nTail.\n")
    assert report.update(path) is True
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Hand-written\n\n") and text.endswith("\n\nTail.\n")
    assert "stale" not in text and "Answer accuracy" in text
    assert report.update(path) is False  # idempotent


def test_committed_results_are_up_to_date() -> None:
    text = (ROOT / "RESULTS.md").read_text(encoding="utf-8")
    assert report.render() in text


def test_readme_block_shows_the_test_headline_and_its_run_ids() -> None:
    block = report.render_readme()
    assert block.startswith(report.README_START) and block.endswith(report.README_END)
    assert "Answer accuracy" in block and "Abstention recall" in block
    assert all(f"`{run_id}`" in block for run_id in report.TEST_RUNS.values())
    assert not any(f"`{run_id}`" in block for run_id in report.DEV_RUNS.values())


def test_update_readme_replaces_only_its_block(tmp_path: Path) -> None:
    path = tmp_path / "README.md"
    path.write_text(f"# Intro\n\n{report.README_START}\nold\n{report.README_END}\n\nMore.\n")
    assert report.update_readme(path) is True
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Intro\n\n") and text.endswith("\n\nMore.\n")
    assert "old" not in text
    assert report.update_readme(path) is False  # idempotent


def test_sha_map_covers_every_cited_run() -> None:
    rows = (ROOT / "evals" / "sha_map.csv").read_text(encoding="utf-8").splitlines()[1:]
    old_shas = [row.split(",")[0] for row in rows]
    for run_id in CITED:
        sha = report.load_run(run_id)["summary"]["run"]["git_sha"]
        assert any(old.startswith(sha) for old in old_shas), run_id


def test_committed_readme_is_up_to_date() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert report.render_readme() in text
