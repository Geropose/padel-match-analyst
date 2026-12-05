"""Import rule between layers (CONTRIBUTING.md, docs/ARCHITECTURE.md).

    agent -> tools -> metrics -> schema, court
    ingest -> schema, court        (nothing in the core imports ingest)
    demo -> agent, tools, store    (gradio only here)
    evals -> agent, tools, metrics, schema, store   (never ingest)

Checked statically with ``ast`` on every module under ``src/padel_analyst``
and ``evals/``, so a forbidden import fails CI even if no test executes that
code path. Relative imports are refused, since the rule reads absolute names.
A new module must be added to ``ALLOWED`` on purpose.
"""

import ast
from pathlib import Path

import pytest

PACKAGE = "padel_analyst"
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / PACKAGE
EVALS = ROOT / "evals"

# Layer of a module -> layers it may import from (its own layer is always allowed).
ALLOWED: dict[str, set[str]] = {
    "court": set(),
    "schema": {"court"},
    "synthetic": {"schema", "court"},  # test-data generator, a peer of metrics
    "metrics": {"schema", "court"},
    "tools": {"metrics", "schema", "court"},
    "store": set(),  # recommendations in SQLite, standard library only
    "agent": {"tools", "schema", "court", "store"},  # metrics only through tools
    "ingest": {"schema", "court"},
    "evals": {"agent", "tools", "metrics", "schema", "court", "store"},  # never ingest
    "demo": {"agent", "tools", "schema", "court", "store"},  # the web demo, on top of the agent
}

# Third-party packages that only the agent layer may import (plus any langchain_*).
LLM_PACKAGES = {"langgraph", "langfuse", "google", "ollama", "openai", "anthropic"}
# Heavy optional packages (video extra): only inside functions of ingest/detect.py.
VIDEO_PACKAGES = {"ultralytics", "cv2", "torch"}
# The web UI library (demo extra): only the demo layer.
UI_PACKAGES = {"gradio"}


def _is_llm_package(root: str) -> bool:
    return root in LLM_PACKAGES or root.startswith("langchain")


def _layer(path: Path) -> str:
    """``court`` for court.py, ``ingest`` for ingest/assign.py, ``evals`` for evals/*.py,
    ``""`` for the package's __init__.py."""
    if path.is_relative_to(EVALS):
        return "evals"
    parts = path.relative_to(SRC).with_suffix("").parts
    return "" if parts == ("__init__",) else parts[0]


def _imports(tree: ast.Module) -> list[tuple[str, bool]]:
    """Every imported module name, and whether the import is at module level."""
    top_level = {id(node) for node in ast.walk(tree) if node in tree.body}
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level > 0:  # from ..ingest import x
            names = ["." * node.level + (node.module or "")]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
            if node.module == PACKAGE:  # from padel_analyst import metrics
                names = [f"{PACKAGE}.{alias.name}" for alias in node.names]
        else:
            continue
        found.extend((name, id(node) in top_level) for name in names)
    return found


MODULES = sorted([*SRC.rglob("*.py"), *EVALS.glob("*.py")])


def _module_id(path: Path) -> str:
    return str(path.relative_to(ROOT / "src" if path.is_relative_to(SRC) else ROOT))


def test_every_module_has_a_layer() -> None:
    unknown = {_module_id(p) for p in MODULES if _layer(p) not in {*ALLOWED, ""}}
    assert not unknown, f"add these to ALLOWED in tests/test_layers.py: {sorted(unknown)}"


@pytest.mark.parametrize("path", MODULES, ids=_module_id)
def test_imports_respect_the_layers(path: Path) -> None:
    layer = _layer(path)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for name, top_level in _imports(tree):
        assert not name.startswith("."), f"use an absolute import, the layer rule reads it ({name})"
        root = name.split(".")[0]
        if root == PACKAGE:
            target = name.split(".")[1] if "." in name else ""
            if layer and target and target != layer:
                assert target in ALLOWED[layer], f"{layer} must not import {target} ({name})"
        elif _is_llm_package(root):
            assert layer == "agent", f"{layer} must not import LLM package {name}"
        elif root in UI_PACKAGES:
            assert layer == "demo", f"{layer} must not import UI package {name}"
        elif root in VIDEO_PACKAGES:
            assert path == SRC / "ingest" / "detect.py", f"{name} only in ingest/detect.py"
            assert not top_level, f"{name} must be imported inside a function"


def test_the_rule_catches_violations() -> None:
    """The checker itself: a module-level ultralytics import and a core->ingest import."""
    tree = ast.parse("import ultralytics\nfrom padel_analyst.ingest import assign\n")
    assert _imports(tree) == [("ultralytics", True), ("padel_analyst.ingest", True)]
    nested = ast.parse("def f():\n    from ultralytics import YOLO\n")
    assert _imports(nested) == [("ultralytics", False)]
    assert "ingest" not in ALLOWED["metrics"] | ALLOWED["tools"] | ALLOWED["agent"]
    assert "ingest" not in ALLOWED["evals"]
    assert _is_llm_package("langchain_ollama") and not _is_llm_package("pandas")


def test_relative_imports_are_reported() -> None:
    """REVISION.md #18: ``from ..ingest import x`` must not slip past the checker."""
    tree = ast.parse("from ..ingest import assign\nfrom . import graph\n")
    assert _imports(tree) == [("..ingest", True), (".", True)]
