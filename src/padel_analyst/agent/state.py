"""Graph state and the structured objects that flow through it (docs/ARCHITECTURE.md §7)."""

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from padel_analyst.schema import Player, TeamId
from padel_analyst.tools import DrillFocus, Evidence, ToolResult

AbstainReason = Literal[
    "not_in_data",
    "identity",
    "other_match",
    "insufficient_coverage",
    "unresolved_ambiguity",
    "out_of_domain",
]
ClarifySlot = Literal["player", "window", "zone", "stat"]
Metric = Literal["distance", "zone_fraction", "zone_seconds", "speed", "partner_spacing"]

MAX_CLARIFICATIONS = 2
MAX_DRAFT_ATTEMPTS = 2


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ParsedQuestion(_Model):
    """What the LLM extracts from the conversation. Code decides what to do with it.

    Every field the question does not state stays ``None``: the model must not
    guess a player, a zone, a statistic or a time window.
    """

    intent: Literal["metric", "ranking", "recommendation", "unsupported"] = Field(
        description=(
            "metric: one number about a player or a pair. ranking: who did most/least of "
            "something. recommendation: what a player should train. unsupported: the "
            "position data cannot answer it."
        )
    )
    player: Player | None = Field(
        default=None,
        description=(
            "The player the question is about: A, B, C or D, when it names the letter as a "
            "player or the reference resolves through the teams. Null if it does not say which."
        ),
    )
    metric: Metric | None = Field(
        default=None,
        description=(
            "distance (metres run), zone_fraction (share of time in a zone), zone_seconds "
            "(time in a zone), speed, partner_spacing (distance between partners)."
        ),
    )
    team: TeamId | None = Field(default=None, description="'1' (A, B) or '2' (C, D).")
    zone: Literal["net", "middle", "back"] | None = Field(
        default=None, description="net (red), middle (medio, transición), back (fondo)."
    )
    stat: Literal["mean", "max"] | None = Field(
        default=None, description="For speed: mean (media, promedio) or max (máxima)."
    )
    order: Literal["most", "least"] | None = Field(
        default=None, description="For rankings: most (más) or least (menos)."
    )
    segment: str | None = Field(default=None, description="Segment name, e.g. set_2.")
    start_min: float | None = Field(default=None, description="Window start, in minutes.")
    end_min: float | None = Field(default=None, description="Window end, in minutes.")
    last_minutes: float | None = Field(
        default=None, description="For 'the last N minutes': N. Code computes the window."
    )
    vague_time: bool = Field(
        default=False,
        description="True if the time reference is vague ('al final', 'cuando se cansó').",
    )
    unsupported_reason: (
        Literal["not_in_data", "identity", "other_match", "out_of_domain"] | None
    ) = None


class Clarification(_Model):
    """One clarifying question the agent asked and the human's reply."""

    slot: ClarifySlot
    question: str
    reply: str


class ToolCallRecord(_Model):
    """A planned tool call: name and arguments (including ``match_id``)."""

    name: str
    args: dict[str, Any]


class Plan(_Model):
    """Deterministic translation of a ParsedQuestion into tool calls.

    ``answer_metric`` names the evidence metric that is the answer (e.g.
    ``zone_seconds:net``); for rankings ``rank_pick`` says which end of the
    ordering is the answer.
    """

    calls: tuple[ToolCallRecord, ...]
    answer_metric: str | None = None
    rank_pick: Literal["first", "last"] | None = None


class Verification(_Model):
    """Result of checking a draft against the evidence."""

    passed: bool
    unsupported_numbers: tuple[str, ...] = ()
    unknown_citations: tuple[str, ...] = ()
    missing_citation: bool = False


class Recommendation(_Model):
    """A training recommendation drafted by the LLM, before human review."""

    focus: DrillFocus
    drill_ids: tuple[str, ...]
    text: str


class Review(_Model):
    """The human's decision on a recommendation."""

    decision: Literal["approve", "edit", "reject"]
    text: str | None = None


class FinalAnswer(_Model):
    """What the user receives. ``action`` and ``value`` are structured: the eval reads them."""

    action: Literal["answer", "abstain", "recommend"]
    text: str
    value: float | str | None = None
    unit: str | None = None
    abstain_reason: AbstainReason | None = None
    evidence_ids: tuple[str, ...] = ()


class Usage(_Model):
    """Model calls and tokens accumulated over a thread."""

    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, input_tokens: int, output_tokens: int) -> "Usage":
        """This usage plus one model call."""
        return Usage(
            model_calls=self.model_calls + 1,
            input_tokens=self.input_tokens + input_tokens,
            output_tokens=self.output_tokens + output_tokens,
        )


class AgentState(TypedDict, total=False):
    """LangGraph state. Every node returns a partial update of these keys."""

    question: str
    match_id: str
    parsed: ParsedQuestion | None
    clarifications: list[Clarification]
    pending_slot: ClarifySlot | None
    decision: Literal["answer", "abstain", "clarify", "recommend"] | None
    abstain_reason: AbstainReason | None
    plan: Plan | None
    tool_calls: list[ToolCallRecord]
    tool_results: list[ToolResult]
    evidence: list[Evidence]
    draft: str | None
    verification: Verification | None
    first_draft_verified: bool | None
    draft_attempts: int
    recommendation: Recommendation | None
    review: Review | None
    final: FinalAnswer | None
    usage: Usage
