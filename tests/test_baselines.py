"""Baselines, the harness loop and the run script, with scripted systems and models."""

import json
from pathlib import Path
from typing import Any, get_args

import pytest
from pydantic import Field

from evals import run_eval
from evals.baselines import AlwaysAbstain, LlmNoTools
from evals.build_questions import default_context
from evals.harness import Turn, run_question
from evals.questions import load_questions
from padel_analyst.agent.fake import ScriptedChatModel
from padel_analyst.agent.prompts import ACTION_RULES, INTERPRET_RULES, match_context
from padel_analyst.agent.state import AbstainReason, ClarifySlot


def _model(*replies: str) -> ScriptedChatModel:
    return ScriptedChatModel(replies=list(replies))


def _by_group(group: str):
    return next(q for q in load_questions(split="dev") if q.group == group)


def test_always_abstain() -> None:
    system = AlwaysAbstain()
    assert system.ask("?", "synthetic-01", "t").action == "abstain"
    assert system.resume("t", "B").action == "abstain"


def test_llm_no_tools_answers_from_json_with_usage() -> None:
    system = LlmNoTools(_model('{"action": "answer", "value": 2400, "unit": "m"}'), "fake:m")
    turn = system.ask("¿Cuánto corrió C?", "synthetic-01", "t1")
    assert (turn.action, turn.value, turn.unit) == ("answer", 2400, "m")
    assert (turn.usage.model_calls, turn.usage.input_tokens, turn.usage.output_tokens) == (
        1,
        100,
        20,
    )


def test_llm_no_tools_invalid_output_is_an_error_turn() -> None:
    turn = LlmNoTools(_model("Corrió bastante."), "fake:m").ask("?", "synthetic-01", "t")
    assert turn.action == "error" and turn.error and turn.text == "Corrió bastante."


# --- same rules and same output format as the agent (REVISION.md #2) -------------


def test_llm_no_tools_reads_questions_with_the_agent_rules_and_match_context() -> None:
    """The baseline gets what the agent's interpret node gets, minus 'do not answer'."""
    model = _model('{"action": "abstain", "abstain_reason": "not_in_data"}')
    LlmNoTools(model, "fake:m").ask("?", "synthetic-01", "t")
    system = model.received[0][0].content
    task, reading_rules = INTERPRET_RULES.split("\n", 1)
    assert match_context(default_context().match("synthetic-01").meta) in system
    assert reading_rules in system and ACTION_RULES in system
    assert task not in system  # the agent's interpret node must not answer; the baseline must


class _SchemaRecorder(ScriptedChatModel):
    schemas: list[Any] = Field(default_factory=list)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        self.schemas.append(schema)
        return super().with_structured_output(schema, **kwargs)


def test_llm_no_tools_uses_a_structured_output_schema_like_the_agent() -> None:
    """In the published run three clarifications came back with a dict as clarify_slot
    and were scored as format errors. A JSON schema lets the provider constrain it."""
    model = _SchemaRecorder(replies=['{"action": "clarify", "clarify_slot": "player"}'])
    turn = LlmNoTools(model, "fake:m").ask("?", "synthetic-01", "t")
    assert (turn.action, turn.clarify_slot) == ("clarify", "player")
    (schema,) = model.schemas
    props = schema.model_json_schema()["properties"]

    def enum(name: str) -> set[str]:
        return {v for o in props[name].get("anyOf", [props[name]]) for v in o.get("enum", [])}

    assert enum("action") == {"answer", "abstain", "clarify"}
    assert enum("clarify_slot") == set(get_args(ClarifySlot))
    assert enum("abstain_reason") == set(get_args(AbstainReason))


def test_a_clarify_slot_that_is_not_a_slot_is_still_an_error_turn() -> None:
    reply = '{"action": "clarify", "clarify_slot": {"window": "set_1", "zone": "net"}}'
    turn = LlmNoTools(_model(reply), "fake:m").ask("?", "synthetic-01", "t")
    assert turn.action == "error" and turn.error


def test_clarification_resumes_the_same_thread_with_the_scripted_reply() -> None:
    q = _by_group("ambiguous")
    model = _model(
        json.dumps({"action": "clarify", "clarify_slot": q.expected.slot, "text": "¿Cuál?"}),
        json.dumps({"action": "answer", "value": q.expected.after.value}),
    )
    system = LlmNoTools(model, "fake:m")
    interaction = run_question(system, q, "run")
    assert [t.action for t in interaction.turns] == ["clarify", "answer"]
    _, history = system._threads[f"run:{q.id}"]
    assert [role for role, _ in history] == ["user", "assistant", "user", "assistant"]
    assert history[2][1] == q.expected.reply
    assert all(t.latency_s >= 0 for t in interaction.turns)


def test_no_scripted_reply_for_a_clarification_on_a_clear_question() -> None:
    q = _by_group("quantitative")
    system = LlmNoTools(_model('{"action": "clarify", "clarify_slot": "player"}'), "fake:m")
    assert [t.action for t in run_question(system, q, "run").turns] == ["clarify"]


def test_a_crashing_system_yields_an_error_turn() -> None:
    class Broken:
        name = "broken"

        def ask(self, question: str, match_id: str, thread_id: str) -> Turn:
            raise RuntimeError("quota exceeded")

        def resume(self, thread_id: str, reply: str) -> Turn:
            raise AssertionError("not reached")

    turn = run_question(Broken(), _by_group("quantitative"), "run").turns[0]
    assert turn.action == "error" and turn.error == "RuntimeError: quota exceeded"


def test_run_script_writes_three_files(tmp_path: Path) -> None:
    assert run_eval.main(["--system", "always_abstain", "--out", str(tmp_path)]) == 0
    (run_dir,) = tmp_path.iterdir()
    raw = (run_dir / "raw.jsonl").read_text(encoding="utf-8").splitlines()
    scored = (run_dir / "scored.jsonl").read_text(encoding="utf-8").splitlines()
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(raw) == len(scored) == 30
    assert summary["run"]["split"] == "dev" and summary["run"]["model"] is None
    assert len(summary["run"]["eval_set_hash"]) == 12
    assert summary["headline"]["abstention_recall"]["k"] == 10
    assert summary["headline"]["answer_accuracy"]["k"] == 0
    assert summary["run"]["traced"] is False  # no Langfuse keys in tests


def test_runs_are_traced_with_the_git_sha_as_version_and_filterable_tags() -> None:
    meta = {
        "run_id": "20261203T000000Z-agent-dev",
        "system": "agent",
        "split": "dev",
        "model": "ollama:qwen3.5:9b",
        "eval_set_hash": "fccefcab8c94",
        "git_sha": "ad2e7d7",
    }
    attrs = run_eval.trace_tags(meta)
    assert attrs["version"] == "ad2e7d7"
    assert attrs["tags"] == [
        "run:20261203T000000Z-agent-dev",
        "system:agent",
        "split:dev",
        "model:ollama:qwen3.5:9b",
    ]
    assert attrs["metadata"]["eval_set_hash"] == "fccefcab8c94"


def test_test_split_needs_confirmation(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        run_eval.main(["--system", "always_abstain", "--split", "test", "--out", str(tmp_path)])
    assert (
        run_eval.main(
            [
                "--system",
                "always_abstain",
                "--split",
                "all",
                "--confirm-test",
                "--out",
                str(tmp_path),
            ]
        )
        == 0
    )


def test_make_system_builds_llm_baseline_without_calling_it() -> None:
    system = run_eval.make_system("llm_no_tools", "ollama", "qwen3.5:9b")
    assert system.name == "llm_no_tools" and system.model_label == "ollama:qwen3.5:9b"
    with pytest.raises(ValueError):
        run_eval.make_system("oracle", None, None)


def test_git_sha_is_reported() -> None:
    assert run_eval.git_sha()


def test_rescore_rebuilds_scores_from_raw_turns(tmp_path: Path) -> None:
    assert run_eval.main(["--system", "always_abstain", "--out", str(tmp_path)]) == 0
    (run_dir,) = tmp_path.iterdir()
    (run_dir / "scored.jsonl").write_text("", encoding="utf-8")  # stale scores
    assert run_eval.main(["--rescore", str(run_dir)]) == 0
    assert len((run_dir / "scored.jsonl").read_text(encoding="utf-8").splitlines()) == 30
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["run"]["system"] == "always_abstain" and "rescored" in summary["run"]
    assert summary["secondary"]["unsupported_values"] == {
        "k": 0,
        "n": 30,
        "rate": 0.0,
        "ci95": summary["secondary"]["unsupported_values"]["ci95"],
    }


def test_system_or_rescore_is_required() -> None:
    with pytest.raises(SystemExit):
        run_eval.main([])
