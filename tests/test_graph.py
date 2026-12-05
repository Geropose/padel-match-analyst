"""The agent graph end to end with a scripted model: paths, interrupts, resume, saving.

Every test scripts what the LLM says; everything else (routing, tools,
verification, fallback, storage) is the real code on the committed matches.
"""

from pathlib import Path

import pytest

from evals.agent_system import AgentSystem
from padel_analyst.agent import graph, planning
from padel_analyst.agent.fake import ScriptedChatModel
from padel_analyst.agent.graph import AgentDeps, checkpoint_serde
from padel_analyst.agent.messages import ABSTAIN, REJECTED, SAVED
from padel_analyst.agent.models import structured
from padel_analyst.agent.runner import AgentRunner
from padel_analyst.agent.state import ParsedQuestion
from padel_analyst.store import RecommendationStore
from padel_analyst.tools import ToolContext

ROOT = Path(__file__).resolve().parents[1]
CTX = ToolContext(ROOT / "data" / "matches", ROOT / "data" / "drills.yaml")


@pytest.fixture(autouse=True)
def _strict_checkpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail if a state type is missing from the checkpoint allowlist."""
    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")


def runner(*replies: object) -> tuple[AgentRunner, ScriptedChatModel, RecommendationStore]:
    model = ScriptedChatModel(replies=list(replies))
    store = RecommendationStore()
    return AgentRunner(AgentDeps(model=model, ctx=CTX, store=store)), model, store


def metric(**fields: object) -> dict:
    return {"intent": "metric", **fields}


def test_answer_path_cites_evidence_and_returns_a_structured_value() -> None:
    r, model, _ = runner(metric(metric="distance", player="C"), "C recorrió 2400,0 m [E1].")
    step = r.start("¿Cuántos metros recorrió C?", "synthetic-01", "t")
    final = step.state["final"]
    assert step.interrupt is None
    assert (final.action, final.value, final.unit) == ("answer", 2400.0, "m")
    assert final.text == "C recorrió 2400,0 m [E1]." and final.evidence_ids == ("E1",)
    assert step.state["first_draft_verified"] is True
    assert step.state["usage"].model_calls == 2
    # interpret saw the match context: teams and segments to resolve references
    system_prompt = model.received[0][0].content
    assert "equipo 1: A y B" in system_prompt and "set_2 (minutos 10 a 20)" in system_prompt


def test_ranking_answer_is_a_player() -> None:
    r, _, _ = runner(
        {"intent": "ranking", "metric": "distance", "order": "least"},
        "El que menos corrió fue B, con 2000,0 m [E4].",
    )
    final = r.start("¿Quién corrió menos?", "synthetic-01", "t").state["final"]
    assert (final.value, final.unit) == ("B", "player")


def test_clarify_interrupts_and_resume_answers_on_the_same_thread() -> None:
    r, model, _ = runner(
        metric(metric="distance", segment="set_1"),
        metric(metric="distance", player="B", segment="set_1"),
        "B corrió 1000,0 m en el primer set [E1].",
    )
    step = r.start("¿Cuánto corrió en el primer set?", "synthetic-01", "t")
    assert step.interrupt == {
        "kind": "clarify",
        "slot": "player",
        "question": "¿De qué jugador hablás? Opciones: A, B, C o D.",
    }
    step = r.resume("t", "B")
    assert step.state["final"].value == 1000.0
    assert [c.reply for c in step.state["clarifications"]] == ["B"]
    # the second interpretation saw the whole exchange
    second = [m.content for m in model.received[1][1:]]
    assert second == [
        "¿Cuánto corrió en el primer set?",
        step.state["clarifications"][0].question,
        "B",
    ]


def test_two_unresolved_clarifications_end_in_abstention() -> None:
    r, _, _ = runner(
        metric(metric="distance"), metric(metric="distance"), metric(metric="distance")
    )
    assert r.start("¿Cuánto corrió?", "synthetic-01", "t").interrupt["slot"] == "player"
    assert r.resume("t", "el de la derecha").interrupt["slot"] == "player"
    final = r.resume("t", "el que saca").state["final"]
    assert (final.action, final.abstain_reason) == ("abstain", "unresolved_ambiguity")


@pytest.mark.parametrize(
    ("parsed", "reason"),
    [
        ({"intent": "unsupported", "unsupported_reason": "identity"}, "identity"),
        ({"intent": "unsupported"}, "not_in_data"),
        (metric(), "unresolved_ambiguity"),
    ],
)
def test_unsupported_questions_abstain_with_a_fixed_message(parsed: dict, reason: str) -> None:
    r, _, _ = runner(parsed)
    final = r.start("?", "synthetic-01", "t").state["final"]
    assert (final.action, final.abstain_reason, final.text) == ("abstain", reason, ABSTAIN[reason])


def test_unparseable_interpretation_abstains() -> None:
    r, _, _ = runner("esto no es JSON")
    final = r.start("?", "synthetic-01", "t").state["final"]
    assert final.abstain_reason == "unresolved_ambiguity"


def test_unknown_match_abstains_without_calling_the_model() -> None:
    r, model, _ = runner()
    final = r.start("¿Cuánto corrió A?", "partido-del-martes", "t").state["final"]
    assert final.abstain_reason == "other_match" and model.received == []


def test_low_coverage_is_detected_by_the_data_not_the_wording() -> None:
    r, _, _ = runner(metric(metric="distance", player="D", segment="set_2"))
    step = r.start("¿Cuánto corrió D en el segundo set?", "synthetic-03", "t")
    final = step.state["final"]
    assert (final.action, final.abstain_reason) == ("abstain", "insufficient_coverage")
    assert step.state["tool_calls"][0].name == "distance_covered"


def test_unknown_segment_becomes_a_window_clarification() -> None:
    r, _, _ = runner(
        metric(metric="distance", player="B", segment="tie-break"),
        metric(metric="distance", player="B", segment="set_2"),
        "B corrió 1000,0 m en el set 2 [E1].",
    )
    step = r.start("¿Cuánto corrió B en el tie-break?", "synthetic-01", "t")
    assert step.interrupt["slot"] == "window"
    assert "set_1, set_2" in step.interrupt["question"]
    step = r.resume("t", "Quise decir el set 2")
    assert step.state["final"].value == 1000.0
    assert len(step.state["tool_calls"]) == 2  # the failed call is kept for the eval


def test_failed_draft_is_retried_with_feedback_then_passes() -> None:
    r, model, _ = runner(
        metric(metric="speed", player="D", stat="max"),
        "D llegó a 12,5 m/s [E1].",
        "La velocidad máxima de D fue 3,80 m/s [E1].",
    )
    state = r.start("¿Velocidad máxima de D?", "synthetic-01", "t").state
    assert state["first_draft_verified"] is False
    assert state["final"].text == "La velocidad máxima de D fue 3,80 m/s [E1]."
    retry_prompt = model.received[2][-1].content
    assert "12,5" in retry_prompt and "no pasó la verificación" in retry_prompt


def test_two_failed_drafts_fall_back_to_the_template() -> None:
    r, _, _ = runner(
        metric(metric="speed", player="D", stat="max"),
        "D llegó a 12,5 m/s [E1].",
        "D fue muy rápido.",
    )
    state = r.start("¿Velocidad máxima de D?", "synthetic-01", "t").state
    assert state["final"].text == "D: velocidad máxima, minutos 0 a 20, 3,80 m/s [E1]."
    assert state["final"].value == pytest.approx(3.8)  # never depended on the draft


def test_a_number_from_the_question_does_not_pass_verification() -> None:
    """REVISION.md #3: echoing the user's number is not grounding."""
    r, _, _ = runner(
        metric(metric="distance", player="C"),
        "C recorrió 3000 m [E1].",
        "C recorrió 3000 m [E1].",
    )
    state = r.start("¿C recorrió más de 3000 m?", "synthetic-01", "t").state
    assert state["first_draft_verified"] is False
    assert state["final"].text == "C: distancia recorrida, minutos 0 a 20, 2400,0 m [E1]."


def test_fallback_without_answer_evidence_abstains(monkeypatch: pytest.MonkeyPatch) -> None:
    """REVISION.md #17: no grounded answer to fall back on is an abstention, not an answer."""

    def plan_without_answer(parsed: ParsedQuestion, meta: object) -> object:
        plan = planning.plan_tools(parsed, meta)  # type: ignore[arg-type]
        return plan.model_copy(update={"answer_metric": "no_such_metric"})

    monkeypatch.setattr(graph, "plan_tools", plan_without_answer)
    r, _, _ = runner(
        metric(metric="speed", player="D", stat="max"),
        "D llegó a 12,5 m/s [E1].",
        "D fue muy rápido.",
    )
    final = r.start("¿Velocidad máxima de D?", "synthetic-01", "t").state["final"]
    assert (final.action, final.abstain_reason) == ("abstain", "unresolved_ambiguity")
    assert final.text == ABSTAIN["unresolved_ambiguity"]


RECOMMENDATION = {
    "focus": "net_time",
    "drill_ids": ["volea-volea-red"],
    "text": "B no pisó la red: 0 % del partido [E1]. Conviene trabajar la subida.",
}


@pytest.mark.parametrize(
    ("review", "saved_text", "final_text"),
    [
        ("approve", RECOMMENDATION["text"], f"{RECOMMENDATION['text']}\n\n{SAVED}"),
        (
            {"decision": "edit", "text": "Subir más a la red."},
            "Subir más a la red.",
            f"Subir más a la red.\n\n{SAVED}",
        ),
        ("reject", None, REJECTED),
    ],
)
def test_recommendation_review_paths(
    review: object, saved_text: str | None, final_text: str
) -> None:
    r, _, store = runner({"intent": "recommendation", "player": "B"}, RECOMMENDATION)
    step = r.start("¿Qué tendría que entrenar B?", "synthetic-01", "t")
    assert step.interrupt["kind"] == "review"
    assert step.interrupt["recommendation"]["drill_ids"] == ("volea-volea-red",)
    assert store.all() == []  # nothing is saved before the human decides
    step = r.resume("t", review)
    assert step.state["final"].action == "recommend"
    assert step.state["final"].text == final_text
    assert [rec.text for rec in store.all()] == ([saved_text] if saved_text else [])


def test_saving_twice_for_one_thread_keeps_one_row() -> None:
    """The save node is an upsert by thread_id, so a re-run cannot duplicate."""
    r, _, store = runner({"intent": "recommendation", "player": "B"}, RECOMMENDATION)
    r.start("¿Qué tendría que entrenar B?", "synthetic-01", "t")
    r.resume("t", "approve")
    config = {"configurable": {"thread_id": "t"}}
    r.graph.update_state(config, None, as_node="human_review")  # replay from the save node
    r.graph.invoke(None, config)
    assert len(store.all()) == 1


def test_recommendation_with_drills_outside_its_focus_abstains() -> None:
    bad = RECOMMENDATION | {"drill_ids": ["no-such-drill"]}
    r, _, store = runner({"intent": "recommendation", "player": "B"}, bad)
    final = r.start("¿Qué entreno?", "synthetic-01", "t").state["final"]
    assert final.action == "abstain" and store.all() == []


def test_structured_helper_reports_parse_errors_with_usage() -> None:
    model = ScriptedChatModel(replies=['{"intent": "teleport"}'])
    reply = structured(model, ParsedQuestion, "sys", [("user", "?")])
    assert reply.parsed is None and reply.error and reply.input_tokens == 100


def test_checkpoint_serde_allows_the_state_types() -> None:
    assert checkpoint_serde() is not None


# --- the eval adapter ---------------------------------------------------------


def test_agent_system_reports_turns_with_per_turn_deltas() -> None:
    model = ScriptedChatModel(
        replies=[
            metric(metric="distance", segment="set_1"),
            metric(metric="distance", player="B", segment="set_1"),
            "B corrió 1000,0 m [E1].",
        ]
    )
    system = AgentSystem(model, "fake:scripted", ctx=CTX)
    first = system.ask("¿Cuánto corrió en el primer set?", "synthetic-01", "t")
    assert (first.action, first.clarify_slot, first.tool_calls) == ("clarify", "player", [])
    assert first.usage.model_calls == 1
    second = system.resume("t", "B")
    assert (second.action, second.value, second.unit) == ("answer", 1000.0, "m")
    assert second.usage.model_calls == 2 and len(second.tool_calls) == 1
    assert second.draft_verified is True and second.evidence[0].evidence_id == "E1"


def test_agent_system_maps_abstention_and_review() -> None:
    model = ScriptedChatModel(
        replies=[
            {"intent": "unsupported", "unsupported_reason": "not_in_data"},
            {"intent": "recommendation", "player": "B"},
            RECOMMENDATION,
        ]
    )
    system = AgentSystem(model, "fake:scripted", ctx=CTX)
    turn = system.ask("¿Quién ganó?", "synthetic-01", "t1")
    assert (turn.action, turn.abstain_reason) == ("abstain", "not_in_data")
    assert system.ask("¿Qué entreno?", "synthetic-01", "t2").action == "pending_review"
    assert system.resume("t2", "approve").action == "answer"
