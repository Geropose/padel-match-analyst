"""scripts/build_space.py: what the Space folder contains, and what it must never contain."""

import runpy
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = runpy.run_path(str(ROOT / "scripts" / "build_space.py"))


def test_the_space_folder_has_the_app_the_package_and_only_synthetic_data(tmp_path: Path) -> None:
    out = tmp_path / "space"
    files = {p.relative_to(out).as_posix() for p in SCRIPT["build"](out)}
    assert {"app.py", "requirements.txt", "README.md", "LICENSE", "data/drills.yaml"} <= files
    assert "padel_analyst/demo/ui.py" in files and "padel_analyst/agent/graph.py" in files
    matches = {f.split("/")[2] for f in files if f.startswith("data/matches/")}
    assert matches == {"synthetic-01", "synthetic-02", "synthetic-03"}
    assert not [f for f in files if "__pycache__" in f or f.endswith((".mp4", ".mov", ".pyc"))]
    assert "from padel_analyst.demo.ui import main" in (out / "app.py").read_text(encoding="utf-8")


def test_building_twice_replaces_the_folder(tmp_path: Path) -> None:
    out = tmp_path / "space"
    SCRIPT["build"](out)
    (out / "stale.txt").write_text("old", encoding="utf-8")
    SCRIPT["build"](out)
    assert not (out / "stale.txt").exists()


def test_requirements_follow_pyproject_without_ollama_or_gradio() -> None:
    reqs = SCRIPT["requirements"]()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert set(project["dependencies"]) <= set(reqs)
    assert any(r.startswith("langgraph") for r in reqs)
    assert any(r.startswith("langchain-google-genai") for r in reqs)
    assert not any(r.startswith(("langchain-ollama", "gradio", "ultralytics")) for r in reqs)


def test_the_space_header_pins_a_gradio_the_demo_extra_accepts() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    (gradio,) = project["optional-dependencies"]["demo"]
    assert gradio == "gradio>=6.33,<7"
    major, minor, _ = (int(x) for x in SCRIPT["GRADIO_VERSION"].split("."))
    assert major == 6 and minor >= 33
    header = SCRIPT["README"].split("---")[1]
    assert f"sdk_version: {SCRIPT['GRADIO_VERSION']}" in header
    assert "app_file: app.py" in header and "license: agpl-3.0" in header
