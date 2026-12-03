"""Langfuse tracing: a no-op without keys; with keys, the graph's nodes become tagged spans.

The "on" test never touches the network: the Langfuse client exports to an
in-memory OpenTelemetry exporter.
"""

import logging
from pathlib import Path

import pytest

from padel_analyst.agent import tracing
from padel_analyst.agent.fake import ScriptedChatModel
from padel_analyst.agent.graph import AgentDeps
from padel_analyst.agent.runner import AgentRunner
from padel_analyst.store import RecommendationStore
from padel_analyst.tools import ToolContext

ROOT = Path(__file__).resolve().parents[1]
CTX = ToolContext(ROOT / "data" / "matches", ROOT / "data" / "drills.yaml")


@pytest.fixture(autouse=True)
def _fresh_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tracing, "_warned", False)
    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")


def scripted_runner(callbacks: list | None = None) -> AgentRunner:
    model = ScriptedChatModel(
        replies=[
            {"intent": "metric", "metric": "distance", "segment": "set_1"},
            {"intent": "metric", "metric": "distance", "player": "B", "segment": "set_1"},
            "B corrió 1000,0 m [E1].",
        ]
    )
    deps = AgentDeps(model=model, ctx=CTX, store=RecommendationStore())
    return AgentRunner(deps, callbacks=callbacks)


def test_without_keys_tracing_is_off_with_one_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=tracing.__name__):
        assert tracing.get_callbacks() == []
        assert tracing.get_callbacks() == []
    assert len(caplog.records) == 1 and "tracing is off" in caplog.records[0].message
    with tracing.trace_attributes(version="v", tags=["t"], metadata={"k": "v"}):
        pass
    tracing.flush()


def test_a_key_alone_does_not_turn_tracing_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    assert not tracing.tracing_enabled()


def test_the_runner_works_without_tracing() -> None:
    r = scripted_runner()
    assert r.callbacks == []
    assert r.start("¿Cuánto corrió en el primer set?", "synthetic-01", "t").interrupt
    assert r.resume("t", "B").state["final"].value == 1000.0


def test_with_keys_every_node_is_a_span_tagged_with_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("langfuse")
    from langfuse import Langfuse
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    exporter = InMemorySpanExporter()
    client = Langfuse(
        base_url="http://localhost:9",  # never contacted: spans go to the exporter
        span_exporter=exporter,
        tracer_provider=TracerProvider(),
    )
    r = scripted_runner()  # callbacks=None: the Langfuse handler, because the keys are set
    assert len(r.callbacks) == 1
    with tracing.trace_attributes(
        version="abc1234", tags=["run:r1", "split:dev"], metadata={"run_id": "r1"}
    ):
        r.start("¿Cuánto corrió en el primer set?", "synthetic-01", "r1:q1")
        r.resume("r1:q1", "B")
    client.flush()
    spans = exporter.get_finished_spans()
    client.shutdown()

    names = {s.name for s in spans}
    assert {"padel-agent", "interpret", "decide", "clarify", "run_tools", "verify"} <= names
    assert len({s.context.trace_id for s in spans}) == 2  # question, then the resume
    for span in spans:
        attrs = dict(span.attributes or {})
        assert attrs["session.id"] == "r1:q1"
        assert attrs["langfuse.version"] == "abc1234"
        assert set(attrs["langfuse.trace.tags"]) == {"run:r1", "split:dev"}
