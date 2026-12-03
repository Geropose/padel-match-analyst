"""Chat model providers behind one function (docs/ARCHITECTURE.md §8).

Providers (docs/DECISIONS.md D-03):

- ``ollama``: local, no key. Default model ``qwen3.5:9b``.
- ``gemini``: hosted free tier. The model id is configuration only
  (``PADEL_LLM_MODEL``), because free-tier ids change often; the key comes
  from ``GOOGLE_API_KEY`` (or ``GEMINI_API_KEY``), read by the SDK itself.

Tests never use these: they pass a scripted ``GenericFakeChatModel`` from
``langchain_core`` wherever a model is expected.

Provider packages are imported inside :func:`get_chat_model`, so importing this
module needs only ``langchain-core``. API usage checked against the installed
langchain-ollama 1.2.0 and langchain-google-genai 4.5.4 on 2026-12-03.
"""

import os
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

PROVIDERS = ("ollama", "gemini")
DEFAULT_MODELS = {"ollama": "qwen3.5:9b"}
PROVIDER_ENV = "PADEL_LLM_PROVIDER"
MODEL_ENV = "PADEL_LLM_MODEL"


class ModelConfigError(ValueError):
    """No usable provider/model combination was configured."""


@dataclass(frozen=True)
class ModelSpec:
    """Which provider and model id to use."""

    provider: str
    model_id: str

    @property
    def label(self) -> str:
        """``provider:model``, as recorded in eval runs and the price table."""
        return f"{self.provider}:{self.model_id}"


def model_spec(provider: str | None = None, model_id: str | None = None) -> ModelSpec:
    """Resolve arguments, then ``PADEL_LLM_PROVIDER``/``PADEL_LLM_MODEL``, then defaults.

    The default provider is ``ollama`` (free, local). Gemini has no default
    model id.
    """
    provider = provider or os.environ.get(PROVIDER_ENV) or "ollama"
    if provider not in PROVIDERS:
        raise ModelConfigError(f"unknown provider {provider!r}; choose one of {PROVIDERS}")
    model_id = model_id or os.environ.get(MODEL_ENV) or DEFAULT_MODELS.get(provider)
    if not model_id:
        raise ModelConfigError(f"set {MODEL_ENV} (or --model) to a {provider} model id")
    return ModelSpec(provider, model_id)


def get_chat_model(spec: ModelSpec, json_output: bool = False) -> BaseChatModel:
    """A deterministic-as-possible chat model: temperature 0, thinking off on Ollama.

    ``json_output`` asks the provider to constrain the reply to JSON
    (Ollama ``format="json"``, Gemini ``response_mime_type``).
    """
    if spec.provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=spec.model_id,
            temperature=0,
            reasoning=False,  # short extraction-style replies; thinking only adds latency
            format="json" if json_output else None,
        )
    if spec.provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=spec.model_id,
            temperature=0,
            response_mime_type="application/json" if json_output else None,
        )
    raise ModelConfigError(f"unknown provider {spec.provider!r}")


def _messages(system: str, turns: list[tuple[str, str]]) -> list[BaseMessage]:
    messages: list[BaseMessage] = [SystemMessage(content=system)]
    for role, text in turns:
        messages.append(HumanMessage(content=text) if role == "user" else AIMessage(content=text))
    return messages


@dataclass(frozen=True)
class ChatReply:
    """Text of one model reply and its token usage (0 when the provider reports none)."""

    text: str
    input_tokens: int
    output_tokens: int


def chat(model: BaseChatModel, system: str, turns: list[tuple[str, str]]) -> ChatReply:
    """Send a system prompt plus alternating ``("user"|"assistant", text)`` turns.

    Keeps LangChain message types inside this package, so callers (evals,
    baselines) never import an LLM library.
    """
    reply = model.invoke(_messages(system, turns))
    usage = getattr(reply, "usage_metadata", None) or {}
    return ChatReply(
        text=reply.text,  # joins text parts; Gemini 3 replies with a list of parts
        input_tokens=int(usage.get("input_tokens", 0)),
        output_tokens=int(usage.get("output_tokens", 0)),
    )


@dataclass(frozen=True)
class StructuredReply:
    """A parsed object (or ``None`` with ``error``) and the token usage of the call."""

    parsed: Any
    error: str | None
    input_tokens: int
    output_tokens: int


def structured(
    model: BaseChatModel, schema: type, system: str, turns: list[tuple[str, str]]
) -> StructuredReply:
    """Ask for a ``schema`` instance with the provider's JSON-schema structured output.

    Uses ``with_structured_output(schema, include_raw=True)`` (``json_schema``
    is the default method for both providers), so a reply that does not parse
    comes back as ``error`` instead of an exception, with its usage still read.
    """
    runnable = model.with_structured_output(schema, include_raw=True)
    result = runnable.invoke(_messages(system, turns))
    raw = result.get("raw")
    usage = getattr(raw, "usage_metadata", None) or {}
    error = result.get("parsing_error")
    parsed = result.get("parsed")
    if parsed is None and error is None:
        error = "no structured output"
    return StructuredReply(
        parsed=parsed if error is None else None,
        error=None if error is None else str(error),
        input_tokens=int(usage.get("input_tokens", 0)),
        output_tokens=int(usage.get("output_tokens", 0)),
    )
