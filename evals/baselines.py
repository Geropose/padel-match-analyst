"""Baseline systems (docs/EVAL-PLAN.md §9).

- ``always_abstain``: the floor. Perfect on unanswerable questions, zero on
  everything else. An agent that does not beat it group by group is useless.
- ``llm_no_tools``: the same model as the agent, with the agent's domain text,
  match context and reading rules, and the action rules the agent applies in
  code (``padel_analyst.agent.prompts``). It replies through the same
  structured-output call as the agent's interpret node, with a typed schema.
  It has no tools and no data. Shows how often a model makes up position numbers.
"""

import json
from typing import Any, Literal

from pydantic import BaseModel

from evals.build_questions import default_context
from evals.harness import Turn, Usage
from padel_analyst.agent.models import structured
from padel_analyst.agent.prompts import no_tools_system_prompt
from padel_analyst.agent.state import AbstainReason, ClarifySlot
from padel_analyst.schema import Player
from padel_analyst.tools import ToolContext

ABSTAIN_TEXT = "No puedo responder eso con los datos que tengo."


class AlwaysAbstain:
    """Abstains on every question, without a reason."""

    name = "always_abstain"
    model_label = None

    def ask(self, question: str, match_id: str, thread_id: str) -> Turn:
        """Abstain."""
        return Turn(action="abstain", text=ABSTAIN_TEXT)

    def resume(self, thread_id: str, reply: str) -> Turn:
        """Abstain again (never reached: it never asks)."""
        return Turn(action="abstain", text=ABSTAIN_TEXT)


class NoToolsOutput(BaseModel):
    """The object the baseline model replies with. Its JSON schema goes to the
    provider, which constrains every field to the values listed here."""

    action: Literal["answer", "abstain", "clarify"]
    text: str = ""
    value: float | Player | None = None
    unit: Literal["m", "s", "fraction", "m/s", "player"] | None = None
    clarify_slot: ClarifySlot | None = None
    abstain_reason: AbstainReason | None = None


class LlmNoTools:
    """One chat model, the agent's rules, no tools. Keeps each thread's history in memory.

    ``model`` is any LangChain chat model: a real provider from
    ``agent.models.get_chat_model`` or a scripted fake in tests. ``ctx`` is only
    used to read each match's teams and segments for the prompt, never its data.
    """

    name = "llm_no_tools"

    def __init__(self, model: Any, model_label: str, ctx: ToolContext | None = None) -> None:
        self.model = model
        self.model_label = model_label
        self.ctx = ctx or default_context()
        self._threads: dict[str, tuple[str, list[tuple[str, str]]]] = {}

    def _reply(self, thread_id: str) -> Turn:
        system, turns = self._threads[thread_id]
        reply = structured(self.model, NoToolsOutput, system, turns)
        usage = Usage(
            model_calls=1, input_tokens=reply.input_tokens, output_tokens=reply.output_tokens
        )
        if reply.parsed is None:
            turns.append(("assistant", reply.raw_text))
            return Turn(action="error", text=reply.raw_text, usage=usage, error=reply.error)
        out: NoToolsOutput = reply.parsed
        turns.append(("assistant", json.dumps(out.model_dump(mode="json"), ensure_ascii=False)))
        return Turn(
            action=out.action,
            text=out.text,
            value=out.value,
            unit=out.unit,
            clarify_slot=out.clarify_slot,
            abstain_reason=out.abstain_reason,
            usage=usage,
        )

    def ask(self, question: str, match_id: str, thread_id: str) -> Turn:
        """Start a thread with the system prompt for ``match_id`` and ask."""
        system = no_tools_system_prompt(self.ctx.match(match_id).meta)
        self._threads[thread_id] = (system, [("user", question)])
        return self._reply(thread_id)

    def resume(self, thread_id: str, reply: str) -> Turn:
        """Add the user's clarification to the thread and ask again."""
        self._threads[thread_id][1].append(("user", reply))
        return self._reply(thread_id)
