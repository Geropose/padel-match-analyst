"""The LangGraph agent behind the eval's System interface.

Each ``ask``/``resume`` runs one step of the agent's thread and turns the
result (final answer or interrupt) into a :class:`Turn`. Tool calls and token
usage are reported per turn, as the difference from the previous turn of the
thread, so the scorer never counts them twice.
"""

from typing import Any

from evals.build_questions import default_context
from evals.harness import ToolCall, Turn, Usage
from padel_analyst.agent.graph import AgentDeps
from padel_analyst.agent.runner import AgentRunner, Step
from padel_analyst.store import RecommendationStore
from padel_analyst.tools import ToolContext


class AgentSystem:
    """The agent, with an in-memory checkpointer and recommendation store."""

    name = "agent"

    def __init__(self, model: Any, model_label: str, ctx: ToolContext | None = None) -> None:
        self.model_label = model_label
        self.store = RecommendationStore()
        deps = AgentDeps(model=model, ctx=ctx or default_context(), store=self.store)
        self.runner = AgentRunner(deps)
        self._seen: dict[str, tuple[int, int, int, int]] = {}

    def ask(self, question: str, match_id: str, thread_id: str) -> Turn:
        """Start the thread with the question."""
        return self._turn(thread_id, self.runner.start(question, match_id, thread_id))

    def resume(self, thread_id: str, reply: str) -> Turn:
        """Resume the interrupted thread with the human's reply."""
        return self._turn(thread_id, self.runner.resume(thread_id, reply))

    def _turn(self, thread_id: str, step: Step) -> Turn:
        state = step.state
        calls = state.get("tool_calls", [])
        usage = state.get("usage")
        totals = (
            len(calls),
            usage.model_calls if usage else 0,
            usage.input_tokens if usage else 0,
            usage.output_tokens if usage else 0,
        )
        before = self._seen.get(thread_id, (0, 0, 0, 0))
        self._seen[thread_id] = totals
        common: dict[str, Any] = {
            "tool_calls": [ToolCall(name=c.name, args=c.args) for c in calls[before[0] :]],
            "usage": Usage(
                model_calls=totals[1] - before[1],
                input_tokens=totals[2] - before[2],
                output_tokens=totals[3] - before[3],
            ),
            "evidence": list(state.get("evidence", [])),
            "draft_verified": state.get("first_draft_verified"),
        }
        if step.interrupt is not None:
            payload = step.interrupt
            if payload["kind"] == "clarify":
                return Turn(
                    action="clarify",
                    text=payload["question"],
                    clarify_slot=payload["slot"],
                    **common,
                )
            return Turn(action="pending_review", text=payload["prompt"], **common)
        final = state["final"]
        return Turn(
            action="answer" if final.action == "recommend" else final.action,
            text=final.text,
            value=final.value,
            unit=final.unit,
            abstain_reason=final.abstain_reason,
            **common,
        )
