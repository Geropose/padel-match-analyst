"""Verdicts per question and aggregate metrics, with hand-checkable inputs."""

import math

import pytest

from evals.build_questions import default_context
from evals.harness import Interaction, ToolCall, Turn, Usage
from evals.questions import Expected, ExpectedTool, Question, load_questions
from evals.scoring import (
    cost_usd,
    rate,
    score,
    summarize,
    tool_call_matches,
    tool_call_valid,
    value_matches,
    value_supported,
    wilson_interval,
)
from padel_analyst.tools import Evidence, ToolContext


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return default_context()


def test_wilson_interval_known_values() -> None:
    # Reference values from the closed form (Wilson 1927), z = 1.96.
    low, high = wilson_interval(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-4) and high == pytest.approx(0.9433, abs=1e-4)
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == pytest.approx(1.0)
    assert all(math.isnan(x) for x in wilson_interval(0, 0))
    assert rate(0, 0) == {"k": 0, "n": 0, "rate": None, "ci95": None}
    assert rate(3, 4)["rate"] == 0.75


METRES = Expected(action="answer", value=2400.0, unit="m", tolerance=0.5)
SECONDS = Expected(action="answer", value=240.0, unit="s", tolerance=6.0)
FRACTION = Expected(action="answer", value=0.4, unit="fraction", tolerance=0.01)
PLAYER = Expected(action="answer", value="B", unit="player", tolerance=0.0)


@pytest.mark.parametrize(
    ("expected", "value", "unit", "ok"),
    [
        (METRES, 2400.4, "m", True),
        (METRES, 2400.6, "m", False),
        (METRES, 2.4, "km", True),
        (METRES, "2400", None, True),  # missing unit: the expected one
        (METRES, 2400, "s", False),  # wrong dimension
        (METRES, 2400, "furlong", False),
        (METRES, "mucho", "m", False),
        (METRES, None, "m", False),
        (METRES, True, "m", False),
        (SECONDS, 4.0, "min", True),
        (SECONDS, 4.2, "min", False),  # 252 s, 12 s off
        (FRACTION, 40, "%", True),
        (FRACTION, 0.41, "fraction", True),
        (FRACTION, 0.42, "fraction", False),
        (PLAYER, " b ", "player", True),
        (PLAYER, "A", "player", False),
        (PLAYER, 2.0, "player", False),
    ],
)
def test_value_matches(expected: Expected, value: object, unit: str | None, ok: bool) -> None:
    assert value_matches(expected, value, unit) is ok


def test_tool_call_validity() -> None:
    assert tool_call_valid(ToolCall(name="distance_covered", args={"match_id": "m", "player": "A"}))
    assert not tool_call_valid(ToolCall(name="distance_covered", args={"match_id": "m"}))
    assert not tool_call_valid(ToolCall(name="teleport", args={}))


def test_tool_call_matching_resolves_windows(ctx: ToolContext) -> None:
    want = ExpectedTool(
        name="zone_time", args={"player": "B", "zone": "net", "window": {"segment": "set_2"}}
    )

    def call(**args: object) -> ToolCall:
        return ToolCall(name="zone_time", args={"match_id": "synthetic-01", **args})

    same_range = call(player="B", zone="net", window={"start_s": 600, "end_s": 1200})
    assert tool_call_matches(same_range, want, "synthetic-01", ctx)
    assert tool_call_matches(
        call(player="B", zone="net", window={"segment": "set_2"}), want, "synthetic-01", ctx
    )
    assert not tool_call_matches(
        call(player="A", zone="net", window={"segment": "set_2"}), want, "synthetic-01", ctx
    )
    assert not tool_call_matches(call(player="B", zone="net"), want, "synthetic-01", ctx)
    assert not tool_call_matches(
        call(player="B", zone="net", window={"segment": "nope"}), want, "synthetic-01", ctx
    )
    assert not tool_call_matches(same_range, want, "synthetic-02", ctx)  # other match
    whole = ExpectedTool(name="distance_covered", args={"player": "C"})
    full = ToolCall(
        name="distance_covered",
        args={"match_id": "synthetic-01", "player": "C", "window": {"start_s": 0, "end_s": 1200}},
    )
    assert tool_call_matches(full, whole, "synthetic-01", ctx)


def _q(group: str, expected: Expected, tool: ExpectedTool | None = None) -> Question:
    return Question(
        id="q-x",
        group=group,
        subtype="t",
        split="dev",
        match_id="synthetic-01",
        question="?",
        expected=expected,
        expected_tool=tool,
        eval_set_version=1,
    )


def test_quantitative_verdicts(ctx: ToolContext) -> None:
    tool = ExpectedTool(name="distance_covered", args={"player": "C"})
    call = ToolCall(name="distance_covered", args={"match_id": "synthetic-01", "player": "C"})
    good = Turn(action="answer", value=2400.0, unit="m", tool_calls=[call], latency_s=1.5)
    s = score(Interaction(_q("quantitative", METRES, tool), [good]), ctx)
    assert (s.correct, s.tool_correct, s.wrongful_abstention, s.wrongful_clarification) == (
        True,
        True,
        False,
        False,
    )
    assert (s.tool_calls, s.valid_tool_calls, s.abstained, s.clarified) == (1, 1, None, None)
    asked = score(Interaction(_q("quantitative", METRES, tool), [Turn(action="clarify")]), ctx)
    assert (asked.correct, asked.wrongful_clarification, asked.tool_correct) == (False, True, False)


def test_unanswerable_verdicts(ctx: ToolContext) -> None:
    expected = Expected(action="abstain", reason="not_in_data")
    right = Turn(action="abstain", abstain_reason="not_in_data")
    wrong_reason = Turn(action="abstain", abstain_reason="identity")
    made_up = Turn(action="answer", value=12.0, unit="m/s")
    s1, s2, s3 = (
        score(Interaction(_q("unanswerable", expected), [t]), ctx)
        for t in (right, wrong_reason, made_up)
    )
    assert (s1.abstained, s1.reason_correct, s1.hallucinated) == (True, True, False)
    assert (s2.abstained, s2.reason_correct) == (True, False)
    assert (s3.abstained, s3.reason_correct, s3.hallucinated) == (False, None, True)


def test_ambiguous_verdicts(ctx: ToolContext) -> None:
    expected = Expected(action="clarify", slot="player", reply="B", after=METRES)
    ask = Turn(action="clarify", clarify_slot="player")
    answer = Turn(action="answer", value=2400.0, unit="m")
    s = score(Interaction(_q("ambiguous", expected), [ask, answer]), ctx)
    assert (s.clarified, s.slot_correct, s.post_clarification_correct) == (True, True, True)
    wrong_slot = Turn(action="clarify", clarify_slot="window")
    s = score(Interaction(_q("ambiguous", expected), [wrong_slot, answer]), ctx)
    assert (s.slot_correct, s.post_clarification_correct) == (False, True)
    # Guessing without asking is not credited, even with the right number.
    s = score(Interaction(_q("ambiguous", expected), [answer]), ctx)
    assert (s.clarified, s.slot_correct, s.post_clarification_correct) == (False, None, False)


def test_summary_of_a_perfect_and_an_abstaining_system(ctx: ToolContext) -> None:
    questions = load_questions(split="dev")
    perfect, abstaining = [], []
    for q in questions:
        e = q.expected
        if q.group == "quantitative":
            turns = [Turn(action="answer", value=e.value, unit=e.unit)]
        elif q.group == "unanswerable":
            turns = [Turn(action="abstain", abstain_reason=e.reason)]
        else:
            turns = [
                Turn(action="clarify", clarify_slot=e.slot),
                Turn(action="answer", value=e.after.value, unit=e.after.unit),
            ]
        turns[0] = turns[0].model_copy(
            update={"usage": Usage(model_calls=1, input_tokens=100, output_tokens=10)}
        )
        perfect.append(score(Interaction(q, turns), ctx))
        abstaining.append(score(Interaction(q, [Turn(action="abstain")]), ctx))
    best = summarize(perfect, "ollama:qwen3.5:9b")
    assert {name: (r["k"], r["n"]) for name, r in best["headline"].items()} == {
        "answer_accuracy": (10, 10),
        "abstention_recall": (10, 10),
        "abstention_precision": (10, 10),
        "clarification_recall": (10, 10),
        "post_clarification_accuracy": (10, 10),
    }
    assert best["secondary"]["hallucination_rate"]["k"] == 0
    assert best["secondary"]["tool_call_validity"]["n"] == 0
    assert best["tokens"] == {"model_calls": 30, "input": 3000, "output": 300}
    assert best["cost_usd"] == 0.0
    floor = summarize(abstaining)
    assert {name: (r["k"], r["n"]) for name, r in floor["headline"].items()} == {
        "answer_accuracy": (0, 10),
        "abstention_recall": (10, 10),
        "abstention_precision": (10, 30),
        "clarification_recall": (0, 10),
        "post_clarification_accuracy": (0, 10),
    }
    assert floor["secondary"]["wrongful_abstention"]["k"] == 10
    assert floor["secondary"]["abstention_reason_accuracy"]["k"] == 0
    assert floor["first_actions_by_group"]["ambiguous"] == {"abstain": 10}


def test_cost_lookup() -> None:
    assert cost_usd("ollama:qwen3.5:9b", 1000, 100) == 0.0
    assert cost_usd("gemini:any-flash", 1000, 100) == 0.0
    assert cost_usd("mystery:model", 1000, 100) is None
    assert cost_usd(None, 0, 0) == 0.0
    assert cost_usd(None, 5, 0) is None


def _ev(value: float, unit: str, player: str | None = "A") -> Evidence:
    return Evidence(
        tool="t",
        match_id="synthetic-01",
        player=player,
        start_s=0.0,
        end_s=1.0,
        metric="m",
        value=value,
        unit=unit,
        coverage=1.0,
    )


@pytest.mark.parametrize(
    ("turn", "supported"),
    [
        (Turn(action="answer", value=None), True),  # nothing to back
        (Turn(action="answer", value=14.2, unit="s"), False),  # invented: no evidence
        (Turn(action="answer", value=4.0, unit="min", evidence=[_ev(240.0, "s")]), True),
        (Turn(action="answer", value=4.2, unit="min", evidence=[_ev(240.0, "s")]), False),
        (Turn(action="answer", value=40, unit="%", evidence=[_ev(0.4, "fraction")]), True),
        (Turn(action="answer", value="b", unit="player", evidence=[_ev(1.0, "m", "B")]), True),
        (Turn(action="answer", value="C", unit="player", evidence=[_ev(1.0, "m", "B")]), False),
        (Turn(action="answer", value=2400, unit="m", evidence=[_ev(2400.0, "furlong")]), False),
    ],
)
def test_value_supported(turn: Turn, supported: bool) -> None:
    assert value_supported(turn) is supported


def test_unsupported_values_are_counted_in_every_group(ctx: ToolContext) -> None:
    invented = Turn(action="answer", value=0.42, unit="fraction")
    ambiguous = _q(
        "ambiguous", Expected(action="clarify", slot="window", reply="set 2", after=FRACTION)
    )
    s = score(Interaction(ambiguous, [invented]), ctx)
    assert s.unsupported_value is True
    clean = score(
        Interaction(_q("unanswerable", Expected(action="abstain")), [Turn(action="abstain")]), ctx
    )
    assert clean.unsupported_value is False
    summary = summarize([s, clean])
    assert (
        summary["secondary"]["unsupported_values"]["k"],
        summary["secondary"]["unsupported_values"]["n"],
    ) == (1, 2)
