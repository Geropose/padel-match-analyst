"""The eval question record (one line of ``evals/questions.jsonl``) and its loader."""

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

EVALS_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVALS_DIR / "questions.jsonl"

Group = Literal["quantitative", "unanswerable", "ambiguous"]
Split = Literal["dev", "test"]
AbstainReason = Literal[
    "not_in_data",
    "identity",
    "other_match",
    "insufficient_coverage",
    "unresolved_ambiguity",
    "out_of_domain",
]
ClarifySlot = Literal["player", "window", "zone", "stat"]

# Allowed rounding per unit (docs/EVAL-PLAN.md §6). Not a margin for being wrong.
TOLERANCES: dict[str, float] = {
    "m": 0.5,  # answer given with 1 decimal of metres
    "s": 6.0,  # answer given with 1 decimal of minutes
    "fraction": 0.01,  # answer given as a whole percentage
    "m/s": 0.01,  # answer given with 2 decimals
    "player": 0.0,  # a letter, exact
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Expected(_Strict):
    """What a correct system does.

    ``answer``: ``value`` in ``unit`` within ``tolerance`` (absolute; a player
    letter must match exactly). ``abstain``: with ``reason``. ``clarify``: ask
    for ``slot``; the harness then replies ``reply`` and ``after`` is the
    expected final answer.
    """

    action: Literal["answer", "abstain", "clarify"]
    value: float | str | None = None
    unit: str | None = None
    tolerance: float | None = None
    reason: AbstainReason | None = None
    slot: ClarifySlot | None = None
    reply: str | None = None
    after: "Expected | None" = None


class ExpectedTool(_Strict):
    """The tool call that answers the question; ``args`` exclude ``match_id``."""

    name: str
    args: dict[str, Any]


class Question(_Strict):
    """One eval question, as written to ``questions.jsonl``."""

    id: str
    group: Group
    subtype: str
    split: Split
    match_id: str
    question: str
    expected: Expected
    expected_tool: ExpectedTool | None = None
    provenance: str | None = None
    eval_set_version: int


def load_questions(path: Path = QUESTIONS_PATH, split: str | None = None) -> list[Question]:
    """All questions in file order; only one split if ``split`` is ``dev`` or ``test``."""
    lines = path.read_text(encoding="utf-8").splitlines()
    questions = [Question.model_validate(json.loads(line)) for line in lines if line.strip()]
    return [q for q in questions if split in (None, "all", q.split)]


def eval_set_hash(path: Path = QUESTIONS_PATH) -> str:
    """First 12 hex chars of the SHA-256 of the questions file, recorded with every run."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]
