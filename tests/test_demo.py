"""The web demo: usage limits, the session logic with the scripted model, and the page build."""

from datetime import date
from pathlib import Path

import pytest

from padel_analyst.agent.fake import ScriptedChatModel
from padel_analyst.agent.graph import AgentDeps
from padel_analyst.agent.messages import CLARIFY, SAVED
from padel_analyst.agent.runner import AgentRunner
from padel_analyst.demo.limits import (
    DAILY_EXHAUSTED,
    DAILY_LIMIT_ENV,
    DEFAULT_DAILY_LIMIT,
    SESSION_EXHAUSTED,
    SESSION_LIMIT,
    DailyBudget,
    admit,
    daily_limit_from_env,
)
from padel_analyst.demo.session import (
    EMPTY_MESSAGE,
    EVIDENCE_TITLE,
    MODEL_FAILED,
    USE_REVIEW_BUTTONS,
    DemoChat,
    SessionState,
    drill_names,
)
from padel_analyst.store import RecommendationStore
from padel_analyst.tools import ToolContext

ROOT = Path(__file__).resolve().parents[1]
CTX = ToolContext(ROOT / "data" / "matches", ROOT / "data" / "drills.yaml")
MATCH = "synthetic-01"
RECOMMENDATION = {
    "focus": "net_time",
    "drill_ids": ["volea-volea-red"],
    "text": "B no pisó la red: 0 % del partido [E1]. Conviene trabajar la subida.",
}


class Clock:
    """A settable ``today`` for DailyBudget."""

    def __init__(self) -> None:
        self.day = date(2026, 12, 4)

    def __call__(self) -> date:
        return self.day


def demo(
    *replies: object, daily: int = 100
) -> tuple[DemoChat, ScriptedChatModel, RecommendationStore]:
    model = ScriptedChatModel(replies=list(replies))
    store = RecommendationStore()
    runner = AgentRunner(AgentDeps(model=model, ctx=CTX, store=store), callbacks=[])
    return DemoChat(runner, DailyBudget(daily), drill_names(CTX)), model, store


# --- limits -------------------------------------------------------------------------------


def test_daily_budget_stops_at_the_limit_and_resets_the_next_utc_day() -> None:
    clock = Clock()
    budget = DailyBudget(2, today=clock)
    assert [budget.take(), budget.take(), budget.take()] == [True, True, False]
    assert budget.remaining() == 0
    clock.day = date(2026, 12, 5)
    assert budget.remaining() == 2 and budget.take()


def test_a_session_over_its_limit_never_uses_the_daily_quota() -> None:
    budget = DailyBudget(5)
    assert admit(SESSION_LIMIT, budget) == SESSION_EXHAUSTED
    assert budget.remaining() == 5
    assert admit(SESSION_LIMIT - 1, budget) is None and budget.remaining() == 4


def test_admit_reports_the_daily_limit() -> None:
    budget = DailyBudget(1)
    assert admit(0, budget) is None
    assert admit(0, budget) == DAILY_EXHAUSTED


def test_daily_limit_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DAILY_LIMIT_ENV, raising=False)
    assert daily_limit_from_env() == DEFAULT_DAILY_LIMIT
    monkeypatch.setenv(DAILY_LIMIT_ENV, "40")
    assert daily_limit_from_env() == 40
    monkeypatch.setenv(DAILY_LIMIT_ENV, "0")
    with pytest.raises(ValueError, match="positive"):
        daily_limit_from_env()


# --- session ------------------------------------------------------------------------------


def test_an_answer_comes_with_its_evidence() -> None:
    chat, _, _ = demo(
        {"intent": "metric", "metric": "distance", "player": "C"}, "C recorrió 2400,0 m [E1]."
    )
    messages, state = chat.send("¿Cuántos metros recorrió C?", MATCH, SessionState())
    assert messages[0] == {"role": "assistant", "content": "C recorrió 2400,0 m [E1]."}
    assert messages[1]["metadata"] == {"title": EVIDENCE_TITLE}
    assert messages[1]["content"].startswith("[E1] C, ") and "2400,0 m" in messages[1]["content"]
    assert (state.pending, state.used, state.match_id) == (None, 1, MATCH)


def test_a_clarification_reply_resumes_the_same_thread() -> None:
    chat, _, _ = demo(
        {"intent": "metric", "metric": "distance"},
        {"intent": "metric", "metric": "distance", "player": "B"},
        "B recorrió 2000,0 m [E1].",
    )
    messages, state = chat.send("¿Cuánto corrió?", MATCH, SessionState())
    assert messages == [{"role": "assistant", "content": CLARIFY["player"]}]
    assert state.pending == "clarify"
    thread = state.thread_id
    messages, state = chat.send("B", MATCH, state)
    assert messages[0]["content"] == "B recorrió 2000,0 m [E1]."
    assert (state.thread_id, state.pending, state.used) == (thread, None, 2)


def test_changing_match_while_a_clarification_waits_starts_a_new_thread() -> None:
    chat, _, _ = demo(
        {"intent": "metric", "metric": "distance"},
        {"intent": "unsupported", "unsupported_reason": "not_in_data"},
    )
    _, state = chat.send("¿Cuánto corrió?", MATCH, SessionState())
    _, after = chat.send("¿Quién ganó?", "synthetic-02", state)
    assert after.thread_id != state.thread_id and after.match_id == "synthetic-02"


def test_a_recommendation_waits_for_the_review_buttons() -> None:
    chat, _, store = demo({"intent": "recommendation", "player": "B"}, RECOMMENDATION)
    messages, state = chat.send("¿Qué tendría que entrenar B?", MATCH, SessionState())
    assert state.pending == "review"
    assert "Volea contra volea en la red (`volea-volea-red`)" in messages[0]["content"]
    assert messages[1]["metadata"] == {"title": EVIDENCE_TITLE}  # evidence before deciding
    # Typing instead of deciding: no model call, no quota used.
    messages, same = chat.send("dale", MATCH, state)
    assert messages[0]["content"] == USE_REVIEW_BUTTONS and same == state
    # Editing needs the edited text.
    messages, same = chat.review("edit", "  ", state)
    assert same == state and store.all() == []
    messages, state = chat.review("edit", "Subir más a la red.", state)
    # The evidence was shown before the decision; the saved text comes alone.
    assert messages == [{"role": "assistant", "content": f"Subir más a la red.\n\n{SAVED}"}]
    assert state.pending is None and [r.text for r in store.all()] == ["Subir más a la red."]


def test_review_without_a_pending_recommendation_does_nothing() -> None:
    chat, _, _ = demo()
    assert chat.review("approve", "", SessionState()) == ([], SessionState())


def test_limits_are_checked_before_calling_the_model() -> None:
    chat, model, _ = demo()  # no scripted replies: any model call would fail the test
    messages, state = chat.send("¿Cuánto corrió A?", MATCH, SessionState(used=SESSION_LIMIT))
    assert messages[0]["content"] == SESSION_EXHAUSTED and state.used == SESSION_LIMIT
    chat, model, _ = demo(daily=1)
    chat.budget.take()
    messages, _ = chat.send("¿Cuánto corrió A?", MATCH, SessionState())
    assert messages[0]["content"] == DAILY_EXHAUSTED and model.received == []


def test_an_empty_message_is_not_sent() -> None:
    chat, _, _ = demo()
    messages, state = chat.send("   ", MATCH, SessionState())
    assert messages[0]["content"] == EMPTY_MESSAGE and state.used == 0


def test_a_model_failure_resets_the_thread_and_keeps_the_page_alive() -> None:
    chat, _, _ = demo(RuntimeError("429 quota exceeded"))
    messages, state = chat.send("¿Cuánto corrió A?", MATCH, SessionState())
    assert messages[0]["content"] == MODEL_FAILED
    assert (state.thread_id, state.pending, state.used) == (None, None, 1)


# --- page ---------------------------------------------------------------------------------


def test_the_page_builds_and_states_model_limits_and_source() -> None:
    pytest.importorskip("gradio")
    from padel_analyst.demo.ui import EVAL_MODEL, build_demo, intro

    chat, _, _ = demo()
    page = build_demo(chat, CTX.match_ids(), "gemini:some-flash", "https://example.org/repo")
    assert page.title == "Analista de partidos de pádel"
    hosted = intro("gemini:some-flash", 100, "https://example.org/repo")
    assert "`gemini:some-flash`" in hosted and f"otro modelo (`{EVAL_MODEL}`)" in hosted
    assert f"{SESSION_LIMIT} mensajes por sesión y 100 por día" in hosted
    assert "Privacidad" in hosted and "https://example.org/repo" in hosted
    local = intro(EVAL_MODEL, 100, "https://example.org/repo")
    assert "el mismo con el que se midió" in local and "Privacidad" not in local
