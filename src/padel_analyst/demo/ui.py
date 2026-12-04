"""The Gradio page of the demo (docs/DECISIONS.md D-21). The only module that imports gradio.

Layout: match selector, chat, example questions, and a review box that only
shows while a recommendation waits for the human's decision. All logic lives
in :mod:`padel_analyst.demo.session`; the handlers here only move values
between components. API checked against the installed gradio 6.33.0 on
2026-12-04 (``gr.Chatbot`` uses the messages format by default).
"""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import gradio as gr

from padel_analyst.agent.graph import AgentDeps
from padel_analyst.agent.models import ModelSpec, get_chat_model, model_spec
from padel_analyst.agent.runner import AgentRunner
from padel_analyst.demo.limits import SESSION_LIMIT, DailyBudget, daily_limit_from_env
from padel_analyst.demo.session import DemoChat, SessionState, drill_names
from padel_analyst.store import RecommendationStore
from padel_analyst.tools import ToolContext

DATA_DIR_ENV = "PADEL_DATA_DIR"
SOURCE_URL_ENV = "PADEL_SOURCE_URL"
DEFAULT_SOURCE_URL = "https://github.com/Geropose/padel-match-analyst"
# Events are not callable through Gradio's API clients: a script calling the API
# would get a fresh session state each time and skip the session quota (D-28).
PRIVATE = "private"
# The model every number in RESULTS.md comes from.
EVAL_MODEL = "ollama:qwen3.5:9b"

EXAMPLES = [
    "¿Cuántos metros recorrió C en todo el partido?",
    "¿Qué porcentaje del set 2 estuvo B en la red?",
    "¿Cuánto corrió?",
    "¿Quién ganó el partido?",
    "¿Qué tendría que entrenar A?",
]


def intro(model_label: str, daily_limit: int, source_url: str) -> str:
    """The text above the chat: what the demo is, its model and limits, and the source.

    The free-tier privacy notice only shows for a hosted model (D-27).
    """
    if model_label == EVAL_MODEL:
        model_note = "el mismo con el que se midió el eval del repo."
    else:
        model_note = f"los números del eval del repo son de otro modelo (`{EVAL_MODEL}`)."
    privacy = ""
    if model_label.startswith("gemini:"):
        privacy = (
            "- **Privacidad:** el modelo corre en un tier gratuito, donde el proveedor puede\n"
            "  usar los mensajes para mejorar sus productos. No escribas datos personales.\n"
        )
    return f"""# Analista de partidos de pádel

Un agente que responde preguntas sobre un partido usando **solo** lo que se puede
calcular con las posiciones de los jugadores en la cancha. Si los datos no alcanzan,
se abstiene; si la pregunta es ambigua, pregunta. Cada número viene de una
herramienta determinística y se cita como evidencia `[E1]`.

- **Datos:** partidos sintéticos con valores conocidos. Los jugadores son A, B, C y D
  (equipo 1: A y B; equipo 2: C y D).
- **Modelo:** `{model_label}`; {model_note}
- **Límites:** {SESSION_LIMIT} mensajes por sesión y {daily_limit} por día entre
  todos los usuarios.
{privacy}
Código fuente (AGPL-3.0): [{source_url}]({source_url})
"""


def build_demo(
    chat: DemoChat, match_ids: list[str], model_label: str, source_url: str
) -> gr.Blocks:
    """The page, wired to ``chat``. Does not launch it."""
    with gr.Blocks(title="Analista de partidos de pádel") as demo:
        session = gr.State(SessionState())
        gr.Markdown(intro(model_label, chat.budget.limit, source_url))
        with gr.Row():
            match = gr.Dropdown(match_ids, value=match_ids[0], label="Partido", scale=3)
            reset = gr.Button("Nueva conversación", scale=1)
        chatbot = gr.Chatbot(label="Conversación", height=460)
        with gr.Column(visible=False) as review_box:
            gr.Markdown("**Revisión humana:** la recomendación no se guarda sin tu decisión.")
            edited = gr.Textbox(label="Texto editado (solo para «Guardar editada»)", lines=3)
            with gr.Row():
                approve = gr.Button("Aprobar", variant="primary")
                save_edit = gr.Button("Guardar editada")
                reject = gr.Button("Rechazar", variant="stop")

        box = gr.Textbox(
            label="Tu mensaje", placeholder="Preguntá algo sobre el partido…", submit_btn=True
        )
        gr.Examples(EXAMPLES, inputs=box, label="Ejemplos")

        def on_send(
            text: str, match_id: str, history: list[Any], state: SessionState
        ) -> tuple[Any, ...]:
            replies, state = chat.send(text, match_id, state)
            shown = [{"role": "user", "content": text}] if text.strip() else []
            return (
                "",
                history + shown + replies,
                state,
                gr.Column(visible=state.pending == "review"),
            )

        def on_review(
            decision: Literal["approve", "edit", "reject"],
        ) -> Callable[..., tuple[Any, ...]]:
            def handler(text: str, history: list[Any], state: SessionState) -> tuple[Any, ...]:
                replies, state = chat.review(decision, text, state)
                visible = state.pending == "review"
                return "", history + replies, state, gr.Column(visible=visible)

            return handler

        def on_reset(state: SessionState) -> tuple[Any, ...]:
            # Keep the quota count: a new conversation is not a new session.
            return [], SessionState(used=state.used), gr.Column(visible=False)

        box.submit(
            on_send,
            [box, match, chatbot, session],
            [box, chatbot, session, review_box],
            concurrency_limit=1,
            api_visibility=PRIVATE,
        )
        for button, decision in ((approve, "approve"), (save_edit, "edit"), (reject, "reject")):
            button.click(
                on_review(decision),
                [edited, chatbot, session],
                [edited, chatbot, session, review_box],
                concurrency_limit=1,
                api_visibility=PRIVATE,
            )
        reset_outputs = [chatbot, session, review_box]
        reset.click(on_reset, [session], reset_outputs, api_visibility=PRIVATE)
        match.change(on_reset, [session], reset_outputs, api_visibility=PRIVATE)
    return demo


def create_chat(spec: ModelSpec, data_dir: Path) -> tuple[DemoChat, list[str]]:
    """The agent with an in-memory checkpointer and store (D-30), and the match ids."""
    ctx = ToolContext(data_dir / "matches", data_dir / "drills.yaml")
    deps = AgentDeps(model=get_chat_model(spec), ctx=ctx, store=RecommendationStore())
    chat = DemoChat(AgentRunner(deps), DailyBudget(daily_limit_from_env()), drill_names(ctx))
    return chat, ctx.match_ids()


def main() -> None:
    """Build the demo from the environment and serve it.

    ``PADEL_LLM_PROVIDER`` / ``PADEL_LLM_MODEL`` pick the model (D-27),
    ``PADEL_DATA_DIR`` the data directory (default ``./data``),
    ``PADEL_DEMO_DAILY_LIMIT`` the daily quota (D-28).
    """
    spec = model_spec()
    data_dir = Path(os.environ.get(DATA_DIR_ENV, "data"))
    chat, match_ids = create_chat(spec, data_dir)
    source_url = os.environ.get(SOURCE_URL_ENV, DEFAULT_SOURCE_URL)
    build_demo(chat, match_ids, spec.label, source_url).queue(max_size=20).launch()
