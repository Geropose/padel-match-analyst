"""Model provider selection and the chat helper (no network: nothing is invoked)."""

from typing import ClassVar

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from padel_analyst.agent.models import (
    MODEL_ENV,
    PROVIDER_ENV,
    ModelConfigError,
    ModelSpec,
    chat,
    get_chat_model,
    model_spec,
)
from padel_analyst.agent.prompts import no_tools_system_prompt


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROVIDER_ENV, raising=False)
    monkeypatch.delenv(MODEL_ENV, raising=False)


def test_default_is_local_ollama() -> None:
    assert model_spec() == ModelSpec("ollama", "qwen3.5:9b")
    assert model_spec().label == "ollama:qwen3.5:9b"


def test_environment_then_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PROVIDER_ENV, "ollama")
    monkeypatch.setenv(MODEL_ENV, "gemma4:12b")
    assert model_spec().model_id == "gemma4:12b"
    assert model_spec(model_id="qwen3.5:9b").model_id == "qwen3.5:9b"


def test_gemini_needs_an_explicit_model_and_unknown_providers_fail() -> None:
    with pytest.raises(ModelConfigError, match=MODEL_ENV):
        model_spec("gemini")
    with pytest.raises(ModelConfigError, match="unknown provider"):
        model_spec("openai")
    with pytest.raises(ModelConfigError):
        get_chat_model(ModelSpec("openai", "x"))


def test_ollama_model_is_deterministic_json_without_thinking() -> None:
    model = get_chat_model(ModelSpec("ollama", "qwen3.5:9b"), json_output=True)
    assert type(model).__name__ == "ChatOllama"
    assert (model.model, model.temperature, model.reasoning, model.format) == (
        "qwen3.5:9b",
        0,
        False,
        "json",
    )
    assert get_chat_model(ModelSpec("ollama", "qwen3.5:9b")).format is None


def test_gemini_model_is_built_from_the_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "not-a-real-key")
    model = get_chat_model(ModelSpec("gemini", "some-flash-model"), json_output=True)
    assert type(model).__name__ == "ChatGoogleGenerativeAI"
    assert model.temperature == 0
    assert model.response_mime_type == "application/json"


class _Recorder(GenericFakeChatModel):
    seen: ClassVar[list] = []

    def invoke(self, messages, *args, **kwargs):  # type: ignore[override]
        self.seen.append(messages)
        return super().invoke(messages, *args, **kwargs)


def test_chat_sends_roles_in_order_and_reads_usage() -> None:
    reply = AIMessage(
        content=[{"type": "text", "text": "ho"}, {"type": "text", "text": "la"}],
        usage_metadata={"input_tokens": 11, "output_tokens": 4, "total_tokens": 15},
    )
    model = _Recorder(messages=iter([reply]))
    out = chat(model, "sys", [("user", "q"), ("assistant", "a"), ("user", "r")])
    assert (out.text, out.input_tokens, out.output_tokens) == ("hola", 11, 4)
    sent = model.seen[-1]
    assert [type(m) for m in sent] == [SystemMessage, HumanMessage, AIMessage, HumanMessage]


def test_chat_without_usage_reports_zero() -> None:
    model = GenericFakeChatModel(messages=iter([AIMessage(content="x")]))
    out = chat(model, "sys", [("user", "q")])
    assert (out.input_tokens, out.output_tokens) == (0, 0)


def test_no_tools_prompt_carries_rules_and_zone_limits() -> None:
    prompt = no_tools_system_prompt("synthetic-02")
    assert "synthetic-02" in prompt
    assert "red (menos de 3 m)" in prompt and "fondo (6.95 m o más)" in prompt
    for word in ("insufficient_coverage", "clarify_slot", "JSON"):
        assert word in prompt
