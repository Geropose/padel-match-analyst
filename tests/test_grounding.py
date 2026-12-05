"""Evidence display, draft verification, the template fallback, and the store."""

import pytest

from padel_analyst.agent.grounding import (
    describe_metric,
    display_value,
    evidence_line,
    fallback_text,
    numbers_in,
    time_references,
    verify_draft,
)
from padel_analyst.store import RecommendationStore, StoredRecommendation
from padel_analyst.tools import Evidence


def ev(
    eid: str, metric: str, value: float, unit: str, player: str | None = "A", **kw: object
) -> Evidence:
    fields = {"start_s": 0.0, "end_s": 600.0, "coverage": 1.0, "tool": "zone_time"} | kw
    return Evidence(
        evidence_id=eid,
        match_id="synthetic-01",
        player=player,
        metric=metric,
        value=value,
        unit=unit,
        **fields,  # type: ignore[arg-type]
    )


def test_display_values_use_the_prompted_rounding() -> None:
    assert display_value(1443.5617, "m") == "1443,6 m"
    assert display_value(480.0, "s") == "8,0 min (480 s)"
    assert display_value(0.4, "fraction") == "40 %"
    assert display_value(3.8, "m/s") == "3,80 m/s"
    assert display_value(2.0, "x") == "2 x"
    assert describe_metric("zone_seconds:net") == "tiempo en la red"
    assert describe_metric("zone_fraction:back") == "fracción del tiempo en el fondo"
    assert describe_metric("net_seconds") == "tiempo en la red"  # rank metric
    assert describe_metric("something_new") == "something_new"
    line = evidence_line(ev("E1", "zone_fraction:net", 0.4, "fraction"))
    assert line == "[E1] A, fracción del tiempo en la red, minutos 0 a 10: 40 %"
    pair = ev("E2", "partner_spacing", 5.94, "m", player=None, team="1")
    assert evidence_line(pair).startswith("[E2] pareja 1, separación promedio")


LOWER_BOUND = "(visible el 70 % del tramo: el valor real puede ser mayor)"


@pytest.mark.parametrize(
    ("evidence", "suffix"),
    [
        (ev("E1", "distance", 1680.0, "m", coverage=0.7), f"1680,0 m {LOWER_BOUND}"),
        (ev("E1", "zone_seconds:net", 300.0, "s", coverage=0.7), f"(300 s) {LOWER_BOUND}"),
        (ev("E1", "net_seconds", 300.0, "s", coverage=0.7), f"(300 s) {LOWER_BOUND}"),
        (
            ev("E1", "zone_fraction:net", 0.4, "fraction", coverage=0.7),
            "40 % (visible el 70 % del tramo)",
        ),
        (ev("E1", "max_speed", 5.0, "m/s", coverage=0.7), "5,00 m/s (visible el 70 % del tramo)"),
        (ev("E1", "distance", 2400.0, "m"), "2400,0 m"),  # full coverage: no note
        (ev("E1", "coverage", 0.7, "fraction", coverage=0.7), ": 70 %"),  # the value already is it
    ],
)
def test_evidence_line_shows_partial_coverage(evidence: Evidence, suffix: str) -> None:
    """REVISION.md #10: with partial coverage a cumulative value only counts what was seen."""
    assert evidence_line(evidence).endswith(suffix)


def test_a_draft_may_repeat_the_coverage() -> None:
    dist = ev("E1", "distance", 1680.0, "m", coverage=0.7)
    assert verify_draft(
        "A corrió al menos 1680,0 m [E1]; se lo vio el 70 % del tramo.", [dist]
    ).passed
    assert not verify_draft(
        "A corrió 1680,0 m [E1]; se lo vio el 70 % del tramo.", [ev("E1", "distance", 1680.0, "m")]
    ).passed


def test_numbers_in_ignores_citation_ids() -> None:
    assert numbers_in("A corrió 2400,0 m [E1] y 3.5 m/s [E12]") == ["2400,0", "3.5"]


EVIDENCE = [
    ev("E1", "zone_fraction:net", 0.4, "fraction"),
    ev("E2", "zone_seconds:net", 240.0, "s"),
    ev("E3", "distance", 1443.5617, "m", tool="distance_covered"),
    ev("E4", "max_speed", 3.8, "m/s", tool="speed_stats"),
]


@pytest.mark.parametrize(
    ("draft", "passed"),
    [
        ("A estuvo en la red el 40 % del primer set [E1].", True),
        ("A pasó 4,0 minutos en la red [E2], o sea 240 segundos [E2].", True),
        ("A corrió 1443,6 m [E3].", True),
        ("A corrió 1444 m [E3].", True),  # whole metres also round correctly
        ("A corrió 1443 m [E3].", False),  # wrong rounding
        ("Su velocidad máxima fue 3,80 m/s [E4].", True),
        ("Su velocidad máxima fue 12,5 m/s [E4].", False),  # invented
        ("A estuvo en la red el 40 % [E9].", False),  # nonexistent citation
        ("A estuvo en la red el 40 %.", False),  # no citation
        ("Entre el minuto 0 y el 10, A estuvo el 40 % en la red [E1].", True),  # window
        ("En los primeros 10 minutos A corrió 1443,6 metros [E3].", True),  # window in words
        ("En el set 2 estuvo 40 % [E1].", True),  # 2 is a segment number of the match
        # REVISION.md #3: a number must match an evidence value in its own unit
        ("A corrió 40 m [E3].", False),  # 40 is E1's percentage, not metres
        ("A corrió 10 m [E3].", False),  # 10 is the window end in minutes, not metres
        ("A corrió 2 m [E3].", False),  # 2 is a segment number, not metres
        ("A estuvo el 3,80 % en la red [E1].", False),  # 3,80 is E4's speed, in m/s
        ("A pasó 240 minutos en la red [E2].", False),  # 240 is seconds, not minutes
    ],
)
def test_verify_draft(draft: str, passed: bool) -> None:
    v = verify_draft(draft, EVIDENCE, time_refs=[1, 2])
    assert v.passed is passed


def test_window_length_is_a_time_reference() -> None:
    last_five = [ev("E1", "distance", 300.0, "m", start_s=900.0, end_s=1200.0)]
    assert verify_draft("En los últimos 5 minutos A corrió 300,0 m [E1].", last_five).passed
    assert not verify_draft("A corrió 5 m [E1].", last_five).passed


def test_time_references_are_the_segment_numbers() -> None:
    assert time_references(["set_1", "set_2", "tie-break"]) == [1.0, 2.0]


def test_verification_reports_what_failed() -> None:
    v = verify_draft("Corrió 99 m [E7].", EVIDENCE)
    assert v.unsupported_numbers == ("99",)
    assert v.unknown_citations == ("E7",)
    assert not v.missing_citation
    assert verify_draft("Nada.", EVIDENCE).missing_citation


def test_fallback_text_is_grounded() -> None:
    for e in EVIDENCE:
        text = fallback_text(e)
        assert verify_draft(text, EVIDENCE).passed, text
    rank = ev("E1", "distance", 1400.0, "m", tool="rank_players")
    assert fallback_text(rank) == "A, con distancia recorrida de 1400,0 m (minutos 0 a 10) [E1]."
    pair = ev("E1", "partner_spacing", 5.94, "m", player=None, team="1")
    assert fallback_text(pair).startswith("La pareja 1:")


def test_store_upsert_is_idempotent_by_thread() -> None:
    store = RecommendationStore()
    rec = StoredRecommendation("t1", "synthetic-01", "A", "net_time", ("d1",), "texto", "approve")
    store.save(rec)
    store.save(rec)  # a re-run of the saving node
    assert store.all() == [rec]
    edited = StoredRecommendation("t1", "synthetic-01", "A", "net_time", ("d1",), "otro", "edit")
    store.save(edited)
    assert store.all() == [edited]
    store.save(StoredRecommendation("t2", "synthetic-01", "B", "movement", (), "x", "approve"))
    assert [r.thread_id for r in store.all()] == ["t1", "t2"]
