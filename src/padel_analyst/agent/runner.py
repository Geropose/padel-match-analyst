"""Run the agent one conversation step at a time.

Wraps the compiled graph so callers (the eval adapter, a CLI, the demo) never
touch LangGraph types: ``start`` and ``resume`` return the thread's state and,
if the graph stopped at an ``interrupt()``, its payload.
"""

from dataclasses import dataclass
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Checkpointer, Command

from padel_analyst.agent.graph import AgentDeps, build_graph, checkpoint_serde
from padel_analyst.agent.state import AgentState


@dataclass(frozen=True)
class Step:
    """Where a thread stands after one invocation.

    ``interrupt`` is the payload of a pending ``interrupt()`` (``kind`` is
    ``clarify`` or ``review``), or ``None`` when ``state["final"]`` is set.
    """

    state: AgentState
    interrupt: dict[str, Any] | None


class AgentRunner:
    """The compiled agent plus its checkpointer (in memory unless one is given)."""

    def __init__(self, deps: AgentDeps, checkpointer: Checkpointer = None) -> None:
        self.graph = build_graph(deps, checkpointer or InMemorySaver(serde=checkpoint_serde()))

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    def _step(self, thread_id: str, out: dict[str, Any]) -> Step:
        state = self.graph.get_state(self._config(thread_id)).values
        pending = out.get("__interrupt__")
        return Step(state=state, interrupt=pending[0].value if pending else None)

    def start(self, question: str, match_id: str, thread_id: str) -> Step:
        """Begin a thread with ``question`` about ``match_id``."""
        out = self.graph.invoke(
            {"question": question, "match_id": match_id}, self._config(thread_id)
        )
        return self._step(thread_id, out)

    def resume(self, thread_id: str, value: Any) -> Step:
        """Answer the pending interrupt of ``thread_id`` (a reply, or a review decision)."""
        out = self.graph.invoke(Command(resume=value), self._config(thread_id))
        return self._step(thread_id, out)
