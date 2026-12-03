"""Baselines, the harness loop and the run script, with scripted systems and models."""

import json
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from evals import run_eval
from evals.baselines import AlwaysAbstain, LlmNoTools, parse_output
from evals.harness import Turn, run_question
from evals.questions import load_questions


def _model(*replies: str) -> GenericFakeChatModel:
    usage = {"input_tokens": 50, "output_tokens": 7, "total_tokens": 57}
    return GenericFakeChatModel(
        messages=iter(AIMessage(content=r, usage_metadata=usage) for r in replies)
    )


def _by_group(group: str):
    return next(q for q in load_questions(split="dev") if q.group == group)


def test_parse_output_accepts_fenced_json_and_rejects_the_rest() -> None:
    out = parse_output('```json\n{"action": "answer", "value": 3.5, "unit": "m/s"}\n```')
    assert (out.action, out.value, out.unit) == ("answer", 3.5, "m/s")
    for bad in ("no sé", '{"value": 1}', '{"action": "guess"}', "[1, 2]"):
        with pytest.raises(ValueError):
            parse_output(bad)


def test_always_abstain() -> None:
    system = AlwaysAbstain()
    assert system.ask("?", "synthetic-01", "t").action == "abstain"
    assert system.resume("t", "B").action == "abstain"


def test_llm_no_tools_answers_from_json_with_usage() -> None:
    system = LlmNoTools(_model('{"action": "answer", "value": 2400, "unit": "m"}'), "fake:m")
    turn = system.ask("¿Cuánto corrió C?", "synthetic-01", "t1")
    assert (turn.action, turn.value, turn.unit) == ("answer", 2400, "m")
    assert (turn.usage.model_calls, turn.usage.input_tokens, turn.usage.output_tokens) == (1, 50, 7)


def test_llm_no_tools_invalid_output_is_an_error_turn() -> None:
    turn = LlmNoTools(_model("Corrió bastante."), "fake:m").ask("?", "synthetic-01", "t")
    assert turn.action == "error" and turn.error and turn.text == "Corrió bastante."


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
