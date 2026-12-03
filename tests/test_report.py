"""RESULTS.md is generated from committed runs; nothing in its tables is typed by hand."""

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
