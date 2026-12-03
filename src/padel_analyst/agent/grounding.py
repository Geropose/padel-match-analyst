"""Evidence presentation, draft verification and the template fallback.

The draft is free text from the LLM; ``verify_draft`` checks it with code:
every number must be one the evidence (or the conversation) contains, at the
rounding the prompt asks for, and every ``[E#]`` citation must exist. If the
model fails twice, ``fallback_text`` builds the answer from the evidence alone.
"""

import re
from collections.abc import Iterable, Sequence

from padel_analyst.agent.state import Verification
from padel_analyst.tools import Evidence

_NUMBER = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?")
_CITATION = re.compile(r"\[(E\d+)\]")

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


def evidence_line(e: Evidence) -> str:
    """One evidence item as the draft prompt shows it, e.g. ``[E1] C, distancia ...: 2400,0 m``."""
    who = e.player or (f"pareja {e.team}" if e.team else "partido")
    return (
        f"[{e.evidence_id}] {who}, {describe_metric(e.metric)}, "
        f"{describe_window(e.start_s, e.end_s)}: {display_value(e.value, e.unit)}"
    )


def _allowed(evidence: Iterable[Evidence]) -> list[tuple[float, float]]:
    """(value, tolerance) pairs a draft may mention, in every display form."""
    allowed: list[tuple[float, float]] = []
    for e in evidence:
        v = e.value
        if e.unit == "m":
            allowed.append((v, _ROUNDING["m"]))
        elif e.unit == "s":
            allowed += [(v / 60, _ROUNDING["min"]), (v, _ROUNDING["s"])]
        elif e.unit == "fraction":
            allowed += [(v * 100, _ROUNDING["%"]), (v, _ROUNDING["fraction"])]
        elif e.unit == "m/s":
            allowed.append((v, _ROUNDING["m/s"]))
        allowed += [(e.start_s / 60, 1e-9), (e.end_s / 60, 1e-9)]
    return allowed


def numbers_in(text: str) -> list[str]:
    """Numbers written in ``text`` (``2400``, ``2400,0``, ``5.11``), without citation ids."""
    return _NUMBER.findall(_CITATION.sub(" ", text))


def verify_draft(
    draft: str, evidence: Sequence[Evidence], context: Iterable[str] = ()
) -> Verification:
    """Check a draft against the evidence.

    Passes when it cites at least one ``[E#]``, every citation exists, and every
    number is either an evidence value at the displayed rounding or a number
    that appears in ``context`` (the question and the human's replies, e.g.
    "minuto 5", "set 2").
    """
    ids = {e.evidence_id for e in evidence}
    cited = _CITATION.findall(draft)
    unknown = tuple(c for c in cited if c not in ids)
    context_numbers = {float(n.replace(",", ".")) for t in context for n in numbers_in(t)}
    allowed = _allowed(evidence)
    unsupported = []
    for raw in numbers_in(draft):
        n = float(raw.replace(",", "."))
        if n in context_numbers:
            continue
        if not any(abs(n - v) <= tol + 1e-9 for v, tol in allowed):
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
