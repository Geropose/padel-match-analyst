"""One browser session of the demo, as plain Python (no gradio).

:class:`DemoChat` turns what the user does (send a message, decide on a
recommendation) into agent steps and chat messages. The per-session state is a
small dataclass that the UI keeps in ``gr.State``; the agent's own state lives
in the runner's checkpointer, keyed by ``thread_id``.

Chat messages are dicts in Gradio's messages format: ``{"role", "content"}``
plus an optional ``metadata`` title, which Gradio shows as a collapsible box.
"""

import logging
import uuid
from dataclasses import dataclass, replace
from typing import Any, Literal, get_args

from padel_analyst.agent.grounding import evidence_line
from padel_analyst.agent.messages import REVIEW_PROMPT
from padel_analyst.agent.runner import AgentRunner, Step
from padel_analyst.demo.limits import DailyBudget, admit
from padel_analyst.tools import DrillFocus, Evidence, ToolContext, call_tool

log = logging.getLogger(__name__)

Message = dict[str, Any]
Pending = Literal["clarify", "review"]

MODEL_FAILED = (
    "El modelo no respondió (puede ser el límite del tier gratuito). "
    "Probá de nuevo en un rato; la conversación se reinició."
)
USE_REVIEW_BUTTONS = (
    "Hay una recomendación esperando tu decisión: usá los botones para aprobarla, "
    "editarla o rechazarla."
)
EMPTY_MESSAGE = "Escribí una pregunta sobre el partido."
EVIDENCE_TITLE = "Evidencia usada"


@dataclass(frozen=True)
class SessionState:
    """What the demo remembers about one browser session.

    ``thread_id`` is the agent thread in progress (``None`` before the first
    question); ``pending`` says whether that thread waits for a clarification
    reply or a review decision; ``used`` counts messages against the session
    quota (D-28).
    """

    thread_id: str | None = None
    match_id: str | None = None
    pending: Pending | None = None
    used: int = 0


def _say(text: str, title: str | None = None) -> Message:
    message: Message = {"role": "assistant", "content": text}
    if title:
        message["metadata"] = {"title": title}
    return message


def drill_names(ctx: ToolContext) -> dict[str, str]:
    """Drill id -> name, for every drill in the catalogue."""
    names: dict[str, str] = {}
    for focus in get_args(DrillFocus):
        for drill in call_tool(ctx, "get_drills", {"focus": focus}).data["drills"]:
            names[drill["id"]] = drill["name"]
    return names


class DemoChat:
    """The agent behind the chat: one runner and one daily budget for every session."""

    def __init__(self, runner: AgentRunner, budget: DailyBudget, drills: dict[str, str]) -> None:
        self.runner = runner
        self.budget = budget
        self.drills = drills

    def send(
        self, text: str, match_id: str, session: SessionState
    ) -> tuple[list[Message], SessionState]:
        """Handle a typed message: a new question, or the reply to a clarifying question.

        Returns the assistant messages to append and the new session state.
        A new question about another match, or after a finished thread, starts
        a new thread.
        """
        text = text.strip()
        if not text:
            return [_say(EMPTY_MESSAGE)], session
        if session.pending == "review":
            return [_say(USE_REVIEW_BUTTONS)], session
        refused = admit(session.used, self.budget)
        if refused:
            return [_say(refused)], session
        session = replace(session, used=session.used + 1)
        resuming = session.pending == "clarify" and session.match_id == match_id
        thread_id = session.thread_id if resuming else uuid.uuid4().hex
        try:
            if resuming:
                step = self.runner.resume(thread_id, text)
            else:
                step = self.runner.start(text, match_id, thread_id)
        except Exception:  # the model is remote; any failure must not break the page
            log.exception("agent step failed")
            return [_say(MODEL_FAILED)], replace(session, thread_id=None, pending=None)
        return self._render(step, replace(session, thread_id=thread_id, match_id=match_id))

    def review(
        self, decision: Literal["approve", "edit", "reject"], text: str, session: SessionState
    ) -> tuple[list[Message], SessionState]:
        """Resume a thread that waits for a review. Uses no quota: it calls no model."""
        if session.pending != "review" or session.thread_id is None:
            return [], session
        value: dict[str, Any] = {"decision": decision}
        if decision == "edit":
            if not text.strip():
                return [_say("Escribí el texto editado antes de guardarlo.")], session
            value["text"] = text.strip()
        step = self.runner.resume(session.thread_id, value)
        return self._render(step, session)

    def _render(self, step: Step, session: SessionState) -> tuple[list[Message], SessionState]:
        """Messages for where the thread stopped: an interrupt or a final answer.

        A recommendation shows its evidence while it waits for review, so the
        human decides with the numbers in view; an answer shows the evidence it cites.
        """
        pending = step.interrupt
        evidence = step.state.get("evidence", [])
        if pending is not None and pending["kind"] == "clarify":
            return [_say(pending["question"])], replace(session, pending="clarify")
        if pending is not None and pending["kind"] == "review":
            rec = pending["recommendation"]
            drills = "\n".join(f"- {self.drills.get(d, d)} (`{d}`)" for d in rec["drill_ids"])
            body = f"{rec['text']}\n\n**Ejercicios:**\n{drills}\n\n{REVIEW_PROMPT}"
            return [_say(body), *_evidence(evidence)], replace(session, pending="review")
        final = step.state["final"]
        cited = [] if final.action == "recommend" else evidence
        cited = [e for e in cited if e.evidence_id in final.evidence_ids]
        return [_say(final.text), *_evidence(cited)], replace(session, pending=None)


def _evidence(items: list[Evidence]) -> list[Message]:
    """One collapsible message listing ``items``, or nothing when there are none."""
    if not items:
        return []
    return [_say("\n".join(evidence_line(e) for e in items), EVIDENCE_TITLE)]
