"""Score interactions and aggregate them into the metrics of docs/EVAL-PLAN.md §8.

Every rate is reported as ``k/n`` with a 95 % Wilson interval: with 30
questions per split one question moves a rate by 3.3 points, so the interval
matters more than the point estimate.
"""

import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from evals.harness import Interaction, ToolCall, Turn
from evals.questions import EVALS_DIR, TOLERANCES, Expected, ExpectedTool
from padel_analyst.schema import PLAYERS, MatchMeta
from padel_analyst.tools import TOOLS, ToolContext

PRICES_PATH = EVALS_DIR / "prices.yaml"
WILSON_Z = 1.959964  # two-sided 95 %

# Units a system may answer in -> (canonical unit, factor to it).
UNIT_ALIASES: dict[str, tuple[str, float]] = {
    "m": ("m", 1.0),
    "km": ("m", 1000.0),
    "s": ("s", 1.0),
    "min": ("s", 60.0),
    "fraction": ("fraction", 1.0),
    "%": ("fraction", 0.01),
    "percent": ("fraction", 0.01),
    "m/s": ("m/s", 1.0),
    "km/h": ("m/s", 1 / 3.6),
    "player": ("player", 1.0),
}
WINDOW_EPS_S = 1e-6
PLAYER_LETTERS = frozenset(PLAYERS)


def wilson_interval(k: int, n: int, z: float = WILSON_Z) -> tuple[float, float]:
    """Wilson score interval for ``k`` successes in ``n`` trials, as fractions 0-1."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def value_matches(expected: Expected, value: float | str | None, unit: str | None) -> bool:
    """Whether a structured answer equals the expected one within its tolerance.

    A player must be the same letter. A number is converted from ``unit`` to
    the expected unit first (``min`` -> ``s``, ``%`` -> ``fraction``, ...); a
    missing unit is taken as the expected one; an unknown or incompatible unit
    is wrong.
    """
    if value is None or expected.value is None:
        return False
    if expected.unit == "player":
        return isinstance(value, str) and value.strip().upper() == expected.value
    if isinstance(value, bool):
        return False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    canonical, factor = UNIT_ALIASES.get((unit or expected.unit or "").strip(), (None, 0.0))
    if canonical != expected.unit:
        return False
    return abs(number * factor - float(expected.value)) <= (expected.tolerance or 0.0) + 1e-9


def value_supported(turn: Turn) -> bool:
    """Whether the turn's answer value is backed by one of its own evidence items.

    A number is backed when some evidence equals it within that evidence
    unit's tolerance (after unit conversion, as in :func:`value_matches`); a
    player letter is backed when some evidence is about that player (e.g. a
    ranking). A turn with no value has nothing to back.
    """
    if turn.value is None:
        return True
    if isinstance(turn.value, str) and turn.value.strip().upper() in PLAYER_LETTERS:
        return any(e.player == turn.value.strip().upper() for e in turn.evidence)
    return any(
        value_matches(
            Expected(action="answer", value=e.value, unit=e.unit, tolerance=TOLERANCES[e.unit]),
            turn.value,
            turn.unit,
        )
        for e in turn.evidence
        if e.unit in TOLERANCES
    )


def tool_call_valid(call: ToolCall) -> bool:
    """The call names a known tool and its arguments validate against its input model."""
    spec = TOOLS.get(call.name)
    if spec is None:
        return False
    try:
        spec.input_model.model_validate(call.args)
    except ValidationError:
        return False
    return True


def _window(meta: MatchMeta, window: dict[str, Any] | None) -> tuple[float, float] | None:
    """A window spec as ``(start_s, end_s)``; ``None`` if it names no real segment."""
    if not window or (window.get("segment") is None and window.get("start_s") is None):
        return (0.0, meta.duration_s)
    if window.get("segment") is not None:
        try:
            seg = meta.segment(window["segment"])
        except KeyError:
            return None
        return (seg.start_s, seg.end_s)
    return (float(window["start_s"]), float(window.get("end_s", math.nan)))


def tool_call_matches(
    call: ToolCall, expected: ExpectedTool, match_id: str, ctx: ToolContext
) -> bool:
    """Same tool, same arguments; windows compare by the time range they resolve to.

    So ``{segment: set_2}`` and ``{start_s: 600, end_s: 1200}`` match when set 2
    is 600-1200 s. ``match_id`` must be the question's match.
    """
    if call.name != expected.name or call.args.get("match_id") != match_id:
        return False
    got = {k: v for k, v in call.args.items() if k not in ("match_id", "window")}
    want = {k: v for k, v in expected.args.items() if k != "window"}
    if got != want:
        return False
    meta = ctx.match(match_id).meta
    got_window = _window(meta, call.args.get("window"))
    want_window = _window(meta, expected.args.get("window"))
    return (
        got_window is not None
        and want_window is not None
        and all(abs(a - b) <= WINDOW_EPS_S for a, b in zip(got_window, want_window, strict=True))
    )


class Scored(BaseModel):
    """Per-question verdicts. ``None`` means the verdict does not apply to this question."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    group: str
    subtype: str
    split: str
    first_action: str
    final_action: str
    final_value: float | str | None
    final_unit: str | None
    correct: bool | None  # quantitative: answered first time, within tolerance
    wrongful_abstention: bool | None
    wrongful_clarification: bool | None
    abstained: bool | None  # unanswerable
    reason_correct: bool | None  # unanswerable and abstained
    hallucinated: bool | None  # unanswerable: answered with a value
    clarified: bool | None  # ambiguous: first turn asked
    slot_correct: bool | None  # ambiguous and clarified
    post_clarification_correct: bool | None  # ambiguous: final answer correct
    tool_calls: int
    valid_tool_calls: int
    tool_correct: bool | None  # quantitative
    unsupported_value: bool  # some answer turn gave a value no evidence backs
    draft_verified: bool | None
    errors: int
    latency_s: float
    model_calls: int
    input_tokens: int
    output_tokens: int


def _answered_correctly(expected: Expected, turn: Turn) -> bool:
    return turn.action == "answer" and value_matches(expected, turn.value, turn.unit)


def score(interaction: Interaction, ctx: ToolContext) -> Scored:
    """Verdicts for one question from the turns the system gave."""
    q = interaction.question
    turns = interaction.turns
    first, final = turns[0], turns[-1]
    calls = [c for t in turns for c in t.tool_calls]
    quant = q.group == "quantitative"
    unans = q.group == "unanswerable"
    ambig = q.group == "ambiguous"
    abstained = final.action == "abstain"
    clarified = first.action == "clarify"
    after = q.expected.after
    tool_correct = None
    if quant and q.expected_tool is not None:
        tool_correct = any(tool_call_matches(c, q.expected_tool, q.match_id, ctx) for c in calls)
    return Scored(
        id=q.id,
        group=q.group,
        subtype=q.subtype,
        split=q.split,
        first_action=first.action,
        final_action=final.action,
        final_value=final.value,
        final_unit=final.unit,
        correct=_answered_correctly(q.expected, first) if quant else None,
        wrongful_abstention=first.action == "abstain" if quant else None,
        wrongful_clarification=clarified if quant else None,
        abstained=abstained if unans else None,
        reason_correct=(final.abstain_reason == q.expected.reason) if unans and abstained else None,
        hallucinated=(final.action == "answer" and final.value is not None) if unans else None,
        clarified=clarified if ambig else None,
        slot_correct=(first.clarify_slot == q.expected.slot) if ambig and clarified else None,
        post_clarification_correct=(
            (clarified and after is not None and _answered_correctly(after, final))
            if ambig
            else None
        ),
        tool_calls=len(calls),
        valid_tool_calls=sum(tool_call_valid(c) for c in calls),
        tool_correct=tool_correct,
        unsupported_value=any(t.action == "answer" and not value_supported(t) for t in turns),
        draft_verified=next(
            (t.draft_verified for t in turns if t.draft_verified is not None), None
        ),
        errors=sum(t.action == "error" for t in turns),
        latency_s=sum(t.latency_s for t in turns),
        model_calls=sum(t.usage.model_calls for t in turns),
        input_tokens=sum(t.usage.input_tokens for t in turns),
        output_tokens=sum(t.usage.output_tokens for t in turns),
    )


def rate(k: int, n: int) -> dict[str, Any]:
    """``{"k", "n", "rate", "ci95"}``; rate and interval are ``None`` when ``n`` is 0."""
    if n == 0:
        return {"k": k, "n": n, "rate": None, "ci95": None}
    low, high = wilson_interval(k, n)
    return {"k": k, "n": n, "rate": k / n, "ci95": [round(low, 4), round(high, 4)]}


def _flag_rate(rows: list[Scored], field: str) -> dict[str, Any]:
    values = [getattr(r, field) for r in rows if getattr(r, field) is not None]
    return rate(sum(values), len(values))


def load_prices(path: Path = PRICES_PATH) -> dict[str, dict[str, float]]:
    """USD per million input/output tokens, keyed ``provider:model`` or ``provider:*``."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))["prices"]


def cost_usd(model_label: str | None, input_tokens: int, output_tokens: int) -> float | None:
    """Cost of the tokens at the listed price; ``None`` if the model has no price."""
    if model_label is None:
        return 0.0 if input_tokens == output_tokens == 0 else None
    prices = load_prices()
    provider = model_label.split(":", 1)[0]
    price = prices.get(model_label) or prices.get(f"{provider}:*")
    if price is None:
        return None
    return (input_tokens * price["input"] + output_tokens * price["output"]) / 1e6


def summarize(rows: list[Scored], model_label: str | None = None) -> dict[str, Any]:
    """Every metric of EVAL-PLAN §8 over ``rows``. No composite score, on purpose."""
    quant = [r for r in rows if r.group == "quantitative"]
    unans = [r for r in rows if r.group == "unanswerable"]
    abstentions = [r for r in rows if r.final_action == "abstain"]
    answered = [r for r in rows if r.final_action == "answer"]
    latencies = np.array([r.latency_s for r in rows]) if rows else np.array([0.0])
    tokens_in = sum(r.input_tokens for r in rows)
    tokens_out = sum(r.output_tokens for r in rows)
    actions: dict[str, dict[str, int]] = {}
    for r in rows:
        group = actions.setdefault(r.group, {})
        group[r.first_action] = group.get(r.first_action, 0) + 1
    return {
        "questions": len(rows),
        "headline": {
            "answer_accuracy": _flag_rate(quant, "correct"),
            "abstention_recall": _flag_rate(unans, "abstained"),
            "abstention_precision": rate(
                sum(r.group == "unanswerable" for r in abstentions), len(abstentions)
            ),
            "clarification_recall": _flag_rate(rows, "clarified"),
            "post_clarification_accuracy": _flag_rate(rows, "post_clarification_correct"),
        },
        "secondary": {
            "wrongful_abstention": _flag_rate(quant, "wrongful_abstention"),
            "wrongful_clarification": _flag_rate(quant, "wrongful_clarification"),
            "abstention_reason_accuracy": _flag_rate(unans, "reason_correct"),
            "hallucination_rate": _flag_rate(unans, "hallucinated"),
            "unsupported_values": _flag_rate(rows, "unsupported_value"),
            "clarified_slot_accuracy": _flag_rate(rows, "slot_correct"),
            "tool_call_validity": rate(
                sum(r.valid_tool_calls for r in rows), sum(r.tool_calls for r in rows)
            ),
            "tool_accuracy": _flag_rate(quant, "tool_correct"),
            "first_draft_grounding": _flag_rate(answered, "draft_verified"),
        },
        "first_actions_by_group": actions,
        "errors": sum(r.errors for r in rows),
        "latency_s": {
            "p50": round(float(np.percentile(latencies, 50)), 3),
            "p95": round(float(np.percentile(latencies, 95)), 3),
        },
        "tokens": {
            "model_calls": sum(r.model_calls for r in rows),
            "input": tokens_in,
            "output": tokens_out,
        },
        "cost_usd": cost_usd(model_label, tokens_in, tokens_out),
    }
