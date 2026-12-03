"""The system interface the eval runs against, and the loop that drives it.

Anything with ``ask``/``resume`` returning a :class:`Turn` can be evaluated:
the agent, a baseline, an ablation (docs/EVAL-PLAN.md §7).
"""

import time
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from evals.questions import Question
from padel_analyst.tools import Evidence

Action = Literal["answer", "abstain", "clarify", "pending_review", "error"]


class ToolCall(BaseModel):
    """One tool call as the system made it: name and raw arguments (with ``match_id``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    args: dict[str, Any]


class Usage(BaseModel):
    """Model usage of one turn: calls and tokens summed over them."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class Turn(BaseModel):
    """One reply of a system to the user.

    ``value`` is structured output, never parsed from ``text``. ``error`` means
    the system failed (exception, invalid model output, quota); it is scored as
    wrong everywhere and counted apart. ``draft_verified`` is whether the first
    draft passed verification (agent only; ``None`` for systems without one).
    ``latency_s`` is wall-clock seconds, measured by the harness.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: Action
    text: str = ""
    value: float | str | None = None
    unit: str | None = None
    clarify_slot: str | None = None
    abstain_reason: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    latency_s: float = 0.0
    draft_verified: bool | None = None
    error: str | None = None


class System(Protocol):
    """A question-answering system under evaluation."""

    name: str

    def ask(self, question: str, match_id: str, thread_id: str) -> Turn:
        """First reply to ``question`` about ``match_id`` in a new conversation."""
        ...

    def resume(self, thread_id: str, reply: str) -> Turn:
        """Next reply after the user answers a clarifying question."""
        ...


@dataclass(frozen=True)
class Interaction:
    """A question and every turn the system gave for it (one, or two after a clarification)."""

    question: Question
    turns: list[Turn]


def _timed(call: Any, *args: Any) -> Turn:
    start = time.perf_counter()
    try:
        turn = call(*args)
    except Exception as exc:  # a crashing system is a result, not a crashed run
        turn = Turn(action="error", error=f"{type(exc).__name__}: {exc}")
    return turn.model_copy(update={"latency_s": time.perf_counter() - start})


def run_question(system: System, question: Question, run_id: str) -> Interaction:
    """Ask once; if the system asks for clarification on an ambiguous question, give
    the scripted reply on the same thread and record the second turn too.

    A clarification on a question that is not ambiguous gets no reply: there is
    nothing scripted to say, and the turn already counts as over-clarifying.
    """
    thread_id = f"{run_id}:{question.id}"
    first = _timed(system.ask, question.question, question.match_id, thread_id)
    turns = [first]
    expected = question.expected
    if first.action == "clarify" and expected.action == "clarify" and expected.reply:
        turns.append(_timed(system.resume, thread_id, expected.reply))
    return Interaction(question, turns)
