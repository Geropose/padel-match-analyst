"""The eval set: computed expectations, stratified splits, and a frozen file."""

from collections import Counter
from pathlib import Path

import pytest
import yaml

from evals.build_questions import (
    SPECS_PATH,
    SpecError,
    build,
    build_question,
    default_context,
    to_jsonl,
)
from evals.questions import QUESTIONS_PATH, eval_set_hash, load_questions
from padel_analyst.tools import ToolContext


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return default_context()


@pytest.fixture(scope="module")
def specs() -> dict:
    return yaml.safe_load(SPECS_PATH.read_text(encoding="utf-8"))


def test_committed_file_is_what_the_builder_writes(specs: dict, ctx: ToolContext) -> None:
    rebuilt = to_jsonl(build(specs, ctx))
    assert QUESTIONS_PATH.read_bytes().decode("utf-8") == rebuilt, (
        "questions.jsonl is stale: run python -m evals.build_questions"
    )


def test_sixty_questions_twenty_per_group_ten_per_split() -> None:
    questions = load_questions()
    assert len(questions) == 60
    assert len({q.id for q in questions}) == 60
    counts = Counter((q.group, q.split) for q in questions)
    assert set(counts.values()) == {10}
    assert len(counts) == 6
    assert {q.eval_set_version for q in questions} == {1}


def test_each_subtype_is_split_as_evenly_as_possible() -> None:
    questions = load_questions()
    by_subtype = Counter((q.group, q.subtype) for q in questions)
    dev = Counter((q.group, q.subtype) for q in questions if q.split == "dev")
    for key, total in by_subtype.items():
        assert dev[key] in (total // 2, (total + 1) // 2), key


def test_expectations_match_the_synthetic_construction() -> None:
    """Spot checks against values the generator guarantees (tests/test_metrics_synthetic.py)."""
    by_text = {q.question: q for q in load_questions()}
    a_net = by_text["¿Qué porcentaje del partido pasó A en la red?"].expected
    assert (a_net.value, a_net.unit, a_net.tolerance) == (0.4, "fraction", 0.01)
    assert by_text["¿Cuántos metros recorrió C en todo el partido?"].expected.value == 2400.0
    assert by_text["¿Cuántos minutos jugó B en la red en todo el partido?"].expected.value == 0.0
    assert by_text["¿Qué distancia hizo B en el partido?"].expected.value == 1990.0  # 2 jumps out
    partner = by_text["¿Cuánto corrió el compañero de A?"].expected
    assert partner.value == 2000.0  # B


def test_group_shapes() -> None:
    for q in load_questions():
        e = q.expected
        if q.group == "quantitative":
            assert e.action == "answer" and e.value is not None and q.expected_tool
        elif q.group == "unanswerable":
            assert e.action == "abstain" and e.reason
            assert (q.expected_tool is not None) == (e.reason == "insufficient_coverage")
        else:
            assert e.action == "clarify" and e.slot and e.reply
            assert e.after is not None and e.after.action == "answer" and q.expected_tool


def _spec(**fields: object) -> dict:
    base = {"subtype": "t", "match_id": "synthetic-01", "question": "?"}
    return base | fields


def test_tied_rankings_are_rejected(ctx: ToolContext) -> None:
    # In set 2 of synthetic-01, A and C both run 1400 m.
    spec = _spec(
        tool="rank_players",
        args={"metric": "distance", "window": {"segment": "set_2"}},
        read="first",
    )
    with pytest.raises(SpecError, match="tied"):
        build_question(ctx, "quantitative", 1, spec, 1)


def test_ranking_answer_is_a_player(ctx: ToolContext) -> None:
    spec = _spec(tool="rank_players", args={"metric": "distance"}, read="last")
    expected = build_question(ctx, "quantitative", 1, spec, 1).expected
    assert (expected.value, expected.unit, expected.tolerance) == ("B", "player", 0.0)


def test_coverage_abstention_must_be_confirmed_by_the_data(ctx: ToolContext) -> None:
    spec = _spec(
        match_id="synthetic-03",
        reason="insufficient_coverage",
        tool="distance_covered",
        args={"player": "D", "window": {"segment": "set_1"}},  # fully visible
    )
    with pytest.raises(SpecError, match="does not refuse"):
        build_question(ctx, "unanswerable", 1, spec, 1)


def test_only_coverage_abstentions_name_a_tool(ctx: ToolContext) -> None:
    spec = _spec(reason="not_in_data", tool="distance_covered", args={"player": "A"})
    with pytest.raises(SpecError, match="only coverage"):
        build_question(ctx, "unanswerable", 1, spec, 1)


def test_failing_tool_and_missing_evidence_are_spec_errors(ctx: ToolContext) -> None:
    bad_segment = _spec(
        tool="distance_covered", args={"player": "A", "window": {"segment": "x"}}, read="distance"
    )
    with pytest.raises(SpecError, match="tool failed"):
        build_question(ctx, "quantitative", 1, bad_segment, 1)
    wrong_read = _spec(tool="distance_covered", args={"player": "A"}, read="max_speed")
    with pytest.raises(SpecError, match="no single evidence"):
        build_question(ctx, "quantitative", 1, wrong_read, 1)


def test_main_writes_the_file(tmp_path: Path) -> None:
    from evals.build_questions import main

    out = tmp_path / "q.jsonl"
    assert main(["--out", str(out)]) == 0
    assert out.read_bytes() == QUESTIONS_PATH.read_bytes()


def test_loader_filters_by_split_and_hash_is_stable() -> None:
    assert {q.split for q in load_questions(split="dev")} == {"dev"}
    assert len(load_questions(split="all")) == 60
    assert eval_set_hash() == eval_set_hash() and len(eval_set_hash()) == 12
