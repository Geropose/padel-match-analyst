"""Evidence presentation, draft verification and the template fallback.

The draft is free text from the LLM; ``verify_draft`` checks it with code:
every number must be an evidence value in the same unit, at the rounding the
prompt asks for, the partial coverage an evidence line shows, or a time
reference (a minute of the window, its length, a segment number); and every
``[E#]`` citation must exist. Numbers the user typed
are not evidence. If the model fails twice, ``fallback_text`` builds the answer
from the evidence alone.

What it does not check: which player or metric a number is attributed to, and
whether a number in minutes is a duration or a window edge ("20 minutos" passes
when the window ends at minute 20).
"""

import re
from collections.abc import Iterable, Sequence

from padel_analyst.agent.state import Verification
from padel_analyst.tools import Evidence

_NUMBER = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?")
_CITATION = re.compile(r"\[(E\d+)\]")
# A number and the unit written right after it, if any. Longer units first:
# "m/s" before "min" before "m".
_QUANTITY = re.compile(
    r"(?<![\w.,])(\d+(?:[.,]\d+)?)\s*"
    r"(km/h|m/s|%|km\b|min(?:uto)?s?\b|seg(?:undo)?s?\b|s\b|m(?:etros?)?\b)?"
)
# Unit as written -> unit class used for matching. Anything absent (km, km/h)
# matches no evidence. ``None`` is a bare number.
_UNIT_CLASS = {"m/s": "m/s", "%": "%", "s": "s", "m": "m"}
_TIME_REF_EPS = 1e-9

# Accepted distance between a number in the text and an evidence value, per
# display form. Half of the last displayed digit, so correct rounding passes.
_ROUNDING = {
    "m": 0.5,  # "2400 m" or "2400,0 m"
    "min": 0.05,  # one decimal of minutes
    "s": 0.5,  # whole seconds
    "%": 0.5,  # whole percent
    "fraction": 0.005,  # two decimals
    "m/s": 0.005,  # two decimals
}
_LABELS = {
    "distance": "distancia recorrida",
    "mean_speed": "velocidad media",
    "max_speed": "velocidad máxima",
    "partner_spacing": "separación promedio entre compañeros",
    "duration": "duración del partido",
    "coverage": "fracción del tiempo visible",
    "net_fraction": "fracción del tiempo en la red",
    "middle_fraction": "fracción del tiempo en el medio",
    "back_fraction": "fracción del tiempo en el fondo",
    "net_seconds": "tiempo en la red",
    "middle_seconds": "tiempo en el medio",
    "back_seconds": "tiempo en el fondo",
}
_ZONES = {"net": "la red", "middle": "el medio", "back": "el fondo"}


def _comma(text: str) -> str:
    return text.replace(".", ",")


def display_value(value: float, unit: str) -> str:
    """How a value is shown to the model and the user (Spanish decimal comma).

    m: 1 decimal; s: minutes with 1 decimal plus whole seconds; fraction: whole
    percent; m/s: 2 decimals.
    """
    if unit == "m":
        return _comma(f"{value:.1f} m")
    if unit == "s":
        return _comma(f"{value / 60:.1f} min") + f" ({value:.0f} s)"
    if unit == "fraction":
        return f"{value * 100:.0f} %"
    if unit == "m/s":
        return _comma(f"{value:.2f} m/s")
    return _comma(f"{value:g} {unit}")


def describe_metric(metric: str) -> str:
    """Spanish label of an evidence metric (``zone_seconds:net`` -> tiempo en la red)."""
    if metric.startswith("zone_fraction:"):
        return f"fracción del tiempo en {_ZONES[metric.split(':')[1]]}"
    if metric.startswith("zone_seconds:"):
        return f"tiempo en {_ZONES[metric.split(':')[1]]}"
    return _LABELS.get(metric, metric)


def describe_window(start_s: float, end_s: float) -> str:
    """``minutos 5 a 10`` style window description."""
    return _comma(f"minutos {start_s / 60:g} a {end_s / 60:g}")


def _is_cumulative(metric: str) -> bool:
    """Metrics that add up over visible time (metres, seconds in a zone)."""
    return metric == "distance" or "_seconds" in metric


def coverage_note(e: Evidence) -> str:
    """``(visible el 70 % del tramo...)`` when the player was not always visible, else ``""``.

    Coverage is the fraction 0-1 of the window's samples where the player was
    tracked. A cumulative value (distance, seconds in a zone) only counts that
    part, so it is a lower bound of the real one; fractions and speeds are not.
    """
    if e.coverage >= 1.0 or e.metric == "coverage":
        return ""
    seen = f"visible el {e.coverage * 100:.0f} % del tramo"
    return f"({seen}: el valor real puede ser mayor)" if _is_cumulative(e.metric) else f"({seen})"


def evidence_line(e: Evidence) -> str:
    """One evidence item as the draft prompt and the demo show it.

    E.g. ``[E1] C, distancia ...: 2400,0 m``, followed by :func:`coverage_note`
    when the player was not visible the whole window.
    """
    who = e.player or (f"pareja {e.team}" if e.team else "partido")
    line = (
        f"[{e.evidence_id}] {who}, {describe_metric(e.metric)}, "
        f"{describe_window(e.start_s, e.end_s)}: {display_value(e.value, e.unit)}"
    )
    note = coverage_note(e)
    return f"{line} {note}" if note else line


def _unit_class(written: str | None) -> str | None:
    """``"min"`` for min/minuto(s), ``"s"`` for s/segundo(s), ``"m"`` for m/metro(s)..."""
    if written is None:
        return None
    if written.startswith("min"):
        return "min"
    if written.startswith("seg"):
        return "s"
    if written.startswith("metro"):
        return "m"
    return _UNIT_CLASS.get(written, "other")


def _allowed(
    evidence: Iterable[Evidence], time_refs: Iterable[float]
) -> list[tuple[str | None, float, float]]:
    """(unit class, value, tolerance) triples a draft may mention.

    Evidence values in every display form; the edges and the length of each
    window, in minutes, bare or with a minute unit; time references bare.
    """
    allowed: list[tuple[str | None, float, float]] = []
    for e in evidence:
        v = e.value
        if e.unit == "m":
            allowed.append(("m", v, _ROUNDING["m"]))
        elif e.unit == "s":
            allowed += [("min", v / 60, _ROUNDING["min"]), ("s", v, _ROUNDING["s"])]
        elif e.unit == "fraction":
            allowed += [("%", v * 100, _ROUNDING["%"]), (None, v, _ROUNDING["fraction"])]
        elif e.unit == "m/s":
            allowed.append(("m/s", v, _ROUNDING["m/s"]))
        for minute in (e.start_s / 60, e.end_s / 60, (e.end_s - e.start_s) / 60):
            allowed += [(None, minute, _TIME_REF_EPS), ("min", minute, _TIME_REF_EPS)]
        if coverage_note(e):  # the evidence line shows it, so the draft may repeat it
            allowed.append(("%", e.coverage * 100, _ROUNDING["%"]))
    allowed += [(None, float(r), _TIME_REF_EPS) for r in time_refs]
    return allowed


def numbers_in(text: str) -> list[str]:
    """Numbers written in ``text`` (``2400``, ``2400,0``, ``5.11``), without citation ids."""
    return _NUMBER.findall(_CITATION.sub(" ", text))


def time_references(segment_names: Iterable[str]) -> list[float]:
    """Numbers in the match's segment names (``set_2`` -> 2), so "el set 2" can be written."""
    return [float(d) for name in segment_names for d in re.findall(r"\d+", name)]


def verify_draft(
    draft: str, evidence: Sequence[Evidence], time_refs: Iterable[float] = ()
) -> Verification:
    """Check a draft against the evidence.

    Passes when it cites at least one ``[E#]``, every citation exists, and every
    number is an evidence value in the unit written after it (metres as ``m``,
    seconds as ``min`` or ``s``, fractions as ``%``, speeds as ``m/s``) at the
    displayed rounding, or a bare time reference: a window edge or length in
    minutes, or one of ``time_refs`` (segment numbers, see
    :func:`time_references`). Numbers from the question are not accepted.
    """
    ids = {e.evidence_id for e in evidence}
    cited = _CITATION.findall(draft)
    unknown = tuple(c for c in cited if c not in ids)
    allowed = _allowed(evidence, time_refs)
    unsupported = []
    for raw, written in _QUANTITY.findall(_CITATION.sub(" ", draft)):
        n = float(raw.replace(",", "."))
        unit = _unit_class(written or None)
        if not any(u == unit and abs(n - v) <= tol + 1e-9 for u, v, tol in allowed):
            unsupported.append(raw)
    return Verification(
        passed=bool(cited) and not unknown and not unsupported,
        unsupported_numbers=tuple(unsupported),
        unknown_citations=unknown,
        missing_citation=not cited,
    )


def fallback_text(answer: Evidence) -> str:
    """A grounded one-line answer built from one evidence item only.

    Used when the LLM draft fails verification twice. For a ranking, ``answer``
    is the evidence of the winning player.
    """
    who = answer.player or (f"La pareja {answer.team}" if answer.team else "El partido")
    window = describe_window(answer.start_s, answer.end_s)
    if answer.tool == "rank_players":
        return (
            f"{who}, con {describe_metric(answer.metric)} de "
            f"{display_value(answer.value, answer.unit)} ({window}) [{answer.evidence_id}]."
        )
    return (
        f"{who}: {describe_metric(answer.metric)}, {window}, "
        f"{display_value(answer.value, answer.unit)} [{answer.evidence_id}]."
    )
