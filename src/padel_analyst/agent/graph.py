"""The LangGraph agent (docs/ARCHITECTURE.md §7).

Two nodes call the LLM: ``interpret`` (question -> ParsedQuestion) and the
drafting nodes (evidence -> sentence). Everything that decides or computes is
code: routing, abstention and clarification (``planning``), tool execution,
draft verification and the template fallback (``grounding``).

Interrupts: ``clarify`` and ``human_review`` only call ``interrupt()``. LangGraph
re-runs a node from its start on resume, so the one side effect (saving an
approved recommendation) lives in its own node, ``save_recommendation``, and
is an idempotent upsert keyed by ``thread_id`` (D-18).
"""

from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Checkpointer, interrupt

from padel_analyst.agent.grounding import (
    evidence_line,
    fallback_text,
    time_references,
    verify_draft,
)
from padel_analyst.agent.messages import ABSTAIN, CLARIFY, REJECTED, REVIEW_PROMPT, SAVED
from padel_analyst.agent.models import chat, structured
from padel_analyst.agent.planning import Route, plan_tools, route, route_tool_error
from padel_analyst.agent.prompts import (
    draft_system_prompt,
    interpret_system_prompt,
    recommend_system_prompt,
)
from padel_analyst.agent.state import (
    MAX_DRAFT_ATTEMPTS,
    AgentState,
    Clarification,
    FinalAnswer,
    ParsedQuestion,
    Plan,
    Recommendation,
    Review,
    ToolCallRecord,
    Usage,
    Verification,
)
from padel_analyst.store import RecommendationStore, StoredRecommendation
from padel_analyst.tools import (
    DrillFocus,
    Evidence,
    ToolContext,
    ToolError,
    ToolResult,
    call_tool,
)

DRILL_FOCUSES: tuple[DrillFocus, ...] = ("net_time", "transition", "movement", "spacing")

# Our pydantic types stored in checkpoints. The serializer only rebuilds types on
# this allowlist: a checkpoint file is never a way to run arbitrary classes.
STATE_TYPES = (
    ParsedQuestion,
    Clarification,
    ToolCallRecord,
    Plan,
    Verification,
    Recommendation,
    Review,
    FinalAnswer,
    Usage,
    ToolResult,
    ToolError,
    Evidence,
)


def checkpoint_serde() -> JsonPlusSerializer:
    """Checkpoint serializer that may rebuild exactly the agent's state types."""
    return JsonPlusSerializer(
        allowed_msgpack_modules=[(t.__module__, t.__name__) for t in STATE_TYPES]
    )


@dataclass(frozen=True)
class AgentDeps:
    """What the nodes need besides the state: a chat model, the data and the store."""

    model: BaseChatModel
    ctx: ToolContext
    store: RecommendationStore


def _usage(state: AgentState) -> Usage:
    return state.get("usage") or Usage()


def _conversation(state: AgentState) -> list[tuple[str, str]]:
    """The question, then each clarifying question and the human's reply."""
    turns = [("user", state["question"])]
    for c in state.get("clarifications", []):
        turns += [("assistant", c.question), ("user", c.reply)]
    return turns


def _route_update(r: Route) -> dict[str, Any]:
    decision = {"plan": "answer", "recommend": "recommend"}.get(r.kind, r.kind)
    return {"decision": decision, "pending_slot": r.slot, "abstain_reason": r.reason}


def _answer_evidence(state: AgentState) -> Evidence | None:
    """The evidence item that is the answer, as the plan says."""
    plan, evidence = state.get("plan"), state.get("evidence", [])
    if plan is None or not evidence:
        return None
    if plan.rank_pick is not None:
        return evidence[0] if plan.rank_pick == "first" else evidence[-1]
    return next((e for e in evidence if e.metric == plan.answer_metric), None)


def build_graph(deps: AgentDeps, checkpointer: Checkpointer = None) -> Any:
    """Compile the agent graph. Interrupts need a checkpointer (InMemorySaver in tests)."""
    model, ctx, store = deps.model, deps.ctx, deps.store

    def interpret(state: AgentState) -> dict[str, Any]:
        if state["match_id"] not in ctx.match_ids():  # nothing to interpret against
            return {"parsed": None, "decision": "abstain", "abstain_reason": "other_match"}
        meta = ctx.match(state["match_id"]).meta
        reply = structured(
            model, ParsedQuestion, interpret_system_prompt(meta), _conversation(state)
        )
        return {
            "parsed": reply.parsed,
            "decision": None,
            "usage": _usage(state).add(reply.input_tokens, reply.output_tokens),
        }

    def decide(state: AgentState) -> dict[str, Any]:
        if state.get("decision") == "abstain":
            return {}
        meta = ctx.match(state["match_id"]).meta
        used = len(state.get("clarifications", []))
        return _route_update(route(state.get("parsed"), used, meta))

    def clarify(state: AgentState) -> dict[str, Any]:
        slot = state["pending_slot"]
        meta = ctx.match(state["match_id"]).meta
        segments = ", ".join(s.name for s in meta.segments) or "todo el partido"
        question = CLARIFY[slot].format(segments=segments)
        reply = interrupt({"kind": "clarify", "slot": slot, "question": question})
        done = Clarification(slot=slot, question=question, reply=str(reply))
        return {
            "clarifications": [*state.get("clarifications", []), done],
            "pending_slot": None,
            "decision": None,
        }

    def plan(state: AgentState) -> dict[str, Any]:
        p = plan_tools(state["parsed"], ctx.match(state["match_id"]).meta)
        return {
            "plan": p,
            "tool_calls": [*state.get("tool_calls", []), *p.calls],
            "tool_results": [],
            "evidence": [],
            "draft": None,
            "draft_attempts": 0,
            "verification": None,
        }

    def run_tools(state: AgentState) -> dict[str, Any]:
        results, evidence = [], []
        for planned in state["plan"].calls:
            result = call_tool(ctx, planned.name, planned.args)
            results.append(result)
            if not result.ok:
                r = route_tool_error(result.error.code, len(state.get("clarifications", [])))
                return {"tool_results": results, "evidence": [], **_route_update(r)}
            for e in result.evidence:
                evidence.append(e.model_copy(update={"evidence_id": f"E{len(evidence) + 1}"}))
        return {"tool_results": results, "evidence": evidence}

    def draft(state: AgentState) -> dict[str, Any]:
        lines = "\n".join(evidence_line(e) for e in state["evidence"])
        conversation = "\n".join(f"{role}: {text}" for role, text in _conversation(state))
        message = f"Conversación:\n{conversation}\n\nEvidencia:\n{lines}"
        previous = state.get("verification")
        if previous is not None and not previous.passed:
            problems = ", ".join(previous.unsupported_numbers + previous.unknown_citations)
            message += (
                "\n\nTu borrador anterior no pasó la verificación"
                + (f" (sin respaldo: {problems})" if problems else " (faltan citas [E#])")
                + ". Escribilo de nuevo usando solo la evidencia."
            )
        reply = chat(model, draft_system_prompt(), [("user", message)])
        return {
            "draft": reply.text.strip(),
            "draft_attempts": state.get("draft_attempts", 0) + 1,
            "usage": _usage(state).add(reply.input_tokens, reply.output_tokens),
        }

    def verify(state: AgentState) -> dict[str, Any]:
        segments = ctx.match(state["match_id"]).meta.segments
        refs = time_references(s.name for s in segments)
        v = verify_draft(state["draft"], state["evidence"], refs)
        update: dict[str, Any] = {"verification": v}
        if state["draft_attempts"] == 1:
            update["first_draft_verified"] = v.passed
        return update

    def fallback(state: AgentState) -> dict[str, Any]:
        answer = _answer_evidence(state)
        if answer is None:  # nothing grounded to answer with: abstain, never "answer"
            return {"decision": "abstain", "abstain_reason": "unresolved_ambiguity"}
        return {"draft": fallback_text(answer)}

    def finalize(state: AgentState) -> dict[str, Any]:
        answer = _answer_evidence(state)
        plan_ = state["plan"]
        value: float | str | None = None
        unit = None
        if answer is not None:
            if plan_.rank_pick is not None:
                value, unit = answer.player, "player"
            else:
                value, unit = answer.value, answer.unit
        ids = tuple(e.evidence_id for e in state["evidence"] if e.evidence_id)
        final = FinalAnswer(
            action="answer", text=state["draft"], value=value, unit=unit, evidence_ids=ids
        )
        return {"final": final}

    def abstain(state: AgentState) -> dict[str, Any]:
        reason = state.get("abstain_reason") or "unresolved_ambiguity"
        final = FinalAnswer(action="abstain", text=ABSTAIN[reason], abstain_reason=reason)
        return {"final": final, "decision": "abstain"}

    def draft_recommendation(state: AgentState) -> dict[str, Any]:
        catalogue = []
        for focus in DRILL_FOCUSES:
            catalogue += call_tool(ctx, "get_drills", {"focus": focus}).data["drills"]
        drills_text = "\n".join(f"- {d['id']} (foco {d['focus']}): {d['name']}" for d in catalogue)
        lines = "\n".join(evidence_line(e) for e in state["evidence"])
        message = (
            f"Pedido: {state['question']}\n\nEvidencia:\n{lines}\n\n"
            f"Catálogo de ejercicios:\n{drills_text}"
        )
        reply = structured(model, Recommendation, recommend_system_prompt(), [("user", message)])
        usage = _usage(state).add(reply.input_tokens, reply.output_tokens)
        rec = reply.parsed
        valid_ids = {d["id"] for d in catalogue if rec is not None and d["focus"] == rec.focus}
        if rec is None or not rec.drill_ids or not set(rec.drill_ids) <= valid_ids:
            return {"abstain_reason": "unresolved_ambiguity", "decision": "abstain", "usage": usage}
        return {"recommendation": rec, "usage": usage}

    def human_review(state: AgentState) -> dict[str, Any]:
        rec = state["recommendation"]
        answer = interrupt(
            {"kind": "review", "prompt": REVIEW_PROMPT, "recommendation": rec.model_dump()}
        )
        if isinstance(answer, str):
            answer = {"decision": answer}
        return {"review": Review.model_validate(answer)}

    def save_recommendation(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        rec, review = state["recommendation"], state["review"]
        store.save(
            StoredRecommendation(
                thread_id=config["configurable"]["thread_id"],
                match_id=state["match_id"],
                player=state["parsed"].player,
                focus=rec.focus,
                drill_ids=rec.drill_ids,
                text=review.text if review.decision == "edit" and review.text else rec.text,
                decision=review.decision,
            )
        )
        return {}

    def finalize_review(state: AgentState) -> dict[str, Any]:
        rec, review = state["recommendation"], state["review"]
        if review.decision == "reject":
            text = REJECTED
        else:
            body = review.text if review.decision == "edit" and review.text else rec.text
            text = f"{body}\n\n{SAVED}"
        ids = tuple(e.evidence_id for e in state["evidence"] if e.evidence_id)
        return {"final": FinalAnswer(action="recommend", text=text, evidence_ids=ids)}

    def after_decide(state: AgentState) -> str:
        decision = state.get("decision")
        if decision == "abstain":
            return "abstain"
        if decision == "clarify":
            return "clarify"
        return "plan_tools"

    def after_run_tools(state: AgentState) -> str:
        decision = state.get("decision")
        if decision in ("abstain", "clarify"):
            return decision
        return "draft_recommendation" if decision == "recommend" else "draft"

    def after_verify(state: AgentState) -> str:
        if state["verification"].passed:
            return "finalize"
        return "draft" if state["draft_attempts"] < MAX_DRAFT_ATTEMPTS else "fallback"

    def after_fallback(state: AgentState) -> str:
        return "abstain" if state.get("decision") == "abstain" else "finalize"

    def after_draft_recommendation(state: AgentState) -> str:
        return "abstain" if state.get("decision") == "abstain" else "human_review"

    def after_review(state: AgentState) -> str:
        return "finalize_review" if state["review"].decision == "reject" else "save_recommendation"

    g = StateGraph(AgentState)
    for name, node in [
        ("interpret", interpret),
        ("decide", decide),
        ("clarify", clarify),
        ("plan_tools", plan),
        ("run_tools", run_tools),
        ("draft", draft),
        ("verify", verify),
        ("fallback", fallback),
        ("finalize", finalize),
        ("abstain", abstain),
        ("draft_recommendation", draft_recommendation),
        ("human_review", human_review),
        ("save_recommendation", save_recommendation),
        ("finalize_review", finalize_review),
    ]:
        g.add_node(name, node)
    g.add_edge(START, "interpret")
    g.add_edge("interpret", "decide")
    g.add_conditional_edges("decide", after_decide, ["abstain", "clarify", "plan_tools"])
    g.add_edge("clarify", "interpret")
    g.add_edge("plan_tools", "run_tools")
    g.add_conditional_edges(
        "run_tools", after_run_tools, ["abstain", "clarify", "draft", "draft_recommendation"]
    )
    g.add_edge("draft", "verify")
    g.add_conditional_edges("verify", after_verify, ["finalize", "draft", "fallback"])
    g.add_conditional_edges("fallback", after_fallback, ["abstain", "finalize"])
    g.add_edge("finalize", END)
    g.add_edge("abstain", END)
    g.add_conditional_edges(
        "draft_recommendation", after_draft_recommendation, ["abstain", "human_review"]
    )
    g.add_conditional_edges(
        "human_review", after_review, ["save_recommendation", "finalize_review"]
    )
    g.add_edge("save_recommendation", "finalize_review")
    g.add_edge("finalize_review", END)
    return g.compile(checkpointer=checkpointer)
