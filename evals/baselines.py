"""Baseline systems (docs/EVAL-PLAN.md §9).

- ``always_abstain``: the floor. Perfect on unanswerable questions, zero on
  everything else. An agent that does not beat it group by group is useless.
- ``llm_no_tools``: the same model with the same rules as the agent
  (``padel_analyst.agent.prompts``), but no tools and no data. Shows how often
  a model makes up position numbers.
"""

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from evals.harness import Turn, Usage
from padel_analyst.agent.models import chat
from padel_analyst.agent.prompts import no_tools_system_prompt

ABSTAIN_TEXT = "No puedo responder eso con los datos que tengo."
_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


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
    """The JSON object the baseline model must reply with."""

    model_config = ConfigDict(extra="ignore")

    action: str
    text: str = ""
    value: float | str | None = None
    unit: str | None = None
    clarify_slot: str | None = None
    abstain_reason: str | None = None


def parse_output(raw: str) -> NoToolsOutput:
    """Parse a model reply as :class:`NoToolsOutput`, tolerating a Markdown code fence.

    Raises ``ValueError`` when it is not a JSON object with a valid ``action``.
    """
    text = raw.strip()
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group(1)
    try:
        output = NoToolsOutput.model_validate(json.loads(text))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ValueError(f"not a valid reply object: {exc}") from None
    if output.action not in ("answer", "abstain", "clarify"):
        raise ValueError(f"unknown action {output.action!r}")
    return output


class LlmNoTools:
    """One chat model, the agent's rules, no tools. Keeps each thread's history in memory.

    ``model`` is any LangChain chat model: a real provider from
    ``agent.models.get_chat_model`` or a scripted fake in tests.
    """

    name = "llm_no_tools"

    def __init__(self, model: Any, model_label: str) -> None:
        self.model = model
        self.model_label = model_label
        self._threads: dict[str, tuple[str, list[tuple[str, str]]]] = {}

    def _reply(self, thread_id: str) -> Turn:
        system, turns = self._threads[thread_id]
        reply = chat(self.model, system, turns)
        turns.append(("assistant", reply.text))
        usage = Usage(
            model_calls=1, input_tokens=reply.input_tokens, output_tokens=reply.output_tokens
        )
        try:
            out = parse_output(reply.text)
        except ValueError as exc:
            return Turn(action="error", text=reply.text, usage=usage, error=str(exc))
        return Turn(
            action=out.action,  # type: ignore[arg-type]  # checked by parse_output
            text=out.text,
            value=out.value,
            unit=out.unit,
            clarify_slot=out.clarify_slot,
            abstain_reason=out.abstain_reason,
            usage=usage,
        )

    def ask(self, question: str, match_id: str, thread_id: str) -> Turn:
        """Start a thread with the system prompt for ``match_id`` and ask."""
        self._threads[thread_id] = (no_tools_system_prompt(match_id), [("user", question)])
        return self._reply(thread_id)

    def resume(self, thread_id: str, reply: str) -> Turn:
        """Add the user's clarification to the thread and ask again."""
        self._threads[thread_id][1].append(("user", reply))
        return self._reply(thread_id)
