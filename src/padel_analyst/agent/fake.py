"""A scripted chat model for tests and CI: replies come from a list, in order.

Supports both ways the agent calls a model: plain ``invoke`` (drafts) and
``with_structured_output(schema, include_raw=True)`` (question parsing). No
network, no randomness, and every prompt it received is kept for assertions.
"""

import json
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field, ValidationError

FAKE_USAGE = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}


class ScriptedChatModel(BaseChatModel):
    """Replies with ``replies`` in order; raises when the script runs out.

    A reply is a ``str`` (plain text, or JSON for structured calls), a ``dict``
    or a pydantic model (structured calls), or an ``Exception`` to raise.
    """

    replies: list[Any]
    received: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _next(self, messages: list[BaseMessage]) -> Any:
        self.received.append(list(messages))
        if not self.replies:
            raise AssertionError("the scripted model ran out of replies")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        reply = self._next(messages)
        text = reply if isinstance(reply, str) else json.dumps(_as_dict(reply))
        message = AIMessage(content=text, usage_metadata=FAKE_USAGE)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def with_structured_output(  # type: ignore[override]
        self, schema: type[BaseModel], *, include_raw: bool = False, **kwargs: Any
    ) -> RunnableLambda:
        """Parse the next scripted reply into ``schema``, like a provider's structured output."""

        def run(messages: Any) -> Any:
            msgs = messages if isinstance(messages, list) else messages.to_messages()
            reply = self._next(msgs)
            raw_text = reply if isinstance(reply, str) else json.dumps(_as_dict(reply))
            raw = AIMessage(content=raw_text, usage_metadata=FAKE_USAGE)
            try:
                parsed, error = schema.model_validate_json(raw_text), None
            except ValidationError as exc:
                parsed, error = None, exc
            if include_raw:
                return {"raw": raw, "parsed": parsed, "parsing_error": error}
            if error is not None:
                raise error
            return parsed

        return RunnableLambda(run)


def _as_dict(reply: Any) -> Any:
    return reply.model_dump(mode="json") if isinstance(reply, BaseModel) else reply
