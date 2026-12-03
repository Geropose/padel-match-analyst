"""Build ``evals/questions.jsonl`` from ``evals/question_specs.yaml``.

    python -m evals.build_questions

Expected values are computed here by calling the same tools the agent will
use, on the committed synthetic matches; nobody types them. The tools are
tested independently against values the synthetic generator guarantees by
construction (tests/test_metrics_synthetic.py, tests/test_tools.py).

The output is deterministic (fixed split seed, fixed rounding), so CI rebuilds
it and fails if the committed file differs. Never edit questions.jsonl by hand.
"""

import argparse
import json
import random
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from evals.questions import (
    EVALS_DIR,
    QUESTIONS_PATH,
    TOLERANCES,
    Expected,
    ExpectedTool,
    Question,
)
from padel_analyst.tools import ToolContext, ToolResult, call_tool

ROOT = EVALS_DIR.parent
SPECS_PATH = EVALS_DIR / "question_specs.yaml"
SPLIT_SEED = 20261203
GROUP_PREFIX = {"quantitative": "quant", "unanswerable": "unans", "ambiguous": "ambig"}
VALUE_DECIMALS = 4


class SpecError(ValueError):
    """A question spec that cannot be turned into a question with a computed answer."""


def default_context() -> ToolContext:
    """Tools over the committed matches in ``data/matches``."""
    return ToolContext(ROOT / "data" / "matches", ROOT / "data" / "drills.yaml")


def _run(ctx: ToolContext, spec: dict[str, Any]) -> ToolResult:
    return call_tool(ctx, spec["tool"], {"match_id": spec["match_id"], **spec["args"]})


def _answer(ctx: ToolContext, spec: dict[str, Any]) -> Expected:
    """Expected answer for a spec with ``tool``, ``args`` and ``read``."""
    result = _run(ctx, spec)
    if not result.ok:
        raise SpecError(f"{spec['question']!r}: tool failed: {result.error}")
    read = spec["read"]
    if read in ("first", "last"):
        ordered = list(result.evidence)
        if read == "last":
            ordered.reverse()
        winner, runner_up = ordered[0], ordered[1]
        # A ranking question only has one right answer if the gap beats the rounding.
        if abs(winner.value - runner_up.value) <= TOLERANCES[winner.unit]:
            raise SpecError(
                f"{spec['question']!r}: {winner.player} and {runner_up.player} are tied "
                f"within the {winner.unit} tolerance; pick another question"
            )
        return Expected(action="answer", value=winner.player, unit="player", tolerance=0.0)
    matches = [e for e in result.evidence if e.metric == read]
    if len(matches) != 1:
        found = [e.metric for e in result.evidence]
        raise SpecError(f"{spec['question']!r}: no single evidence {read!r} in {found}")
    ev = matches[0]
    return Expected(
        action="answer",
        value=round(ev.value, VALUE_DECIMALS),
        unit=ev.unit,
        tolerance=TOLERANCES[ev.unit],
    )


def _abstention(ctx: ToolContext, spec: dict[str, Any]) -> Expected:
    """Expected abstention; a coverage abstention must be confirmed by the data."""
    reason = spec["reason"]
    if reason == "insufficient_coverage":
        result = _run(ctx, spec)
        if result.ok or result.error is None or result.error.code != reason:
            raise SpecError(f"{spec['question']!r}: the tool does not refuse for coverage")
    elif "tool" in spec:
        raise SpecError(f"{spec['question']!r}: only coverage abstentions name a tool")
    return Expected(action="abstain", reason=reason)


def _provenance(spec: dict[str, Any]) -> str | None:
    if "tool" not in spec:
        return None
    args = json.dumps(spec["args"], ensure_ascii=False, sort_keys=True)
    read = spec.get("read", "error")
    return f"tools.{spec['tool']}({spec['match_id']}, {args}) -> {read}"


def build_question(
    ctx: ToolContext, group: str, number: int, spec: dict[str, Any], version: int
) -> Question:
    """One question with its computed expectation; ``split`` is filled in later."""
    if group == "quantitative":
        expected = _answer(ctx, spec)
    elif group == "unanswerable":
        expected = _abstention(ctx, spec)
    else:
        expected = Expected(
            action="clarify", slot=spec["slot"], reply=spec["reply"], after=_answer(ctx, spec)
        )
    tool = ExpectedTool(name=spec["tool"], args=spec["args"]) if "tool" in spec else None
    return Question(
        id=f"q-{GROUP_PREFIX[group]}-{number:03d}",
        group=group,
        subtype=spec["subtype"],
        split="dev",
        match_id=spec["match_id"],
        question=spec["question"],
        expected=expected,
        expected_tool=tool,
        provenance=_provenance(spec),
        eval_set_version=version,
    )


def assign_splits(questions: Iterable[Question], seed: int = SPLIT_SEED) -> list[Question]:
    """Half dev, half test, stratified by group and, within a group, by subtype.

    Per group: each subtype's questions are shuffled with ``seed`` and laid end
    to end in spec order, then alternately assigned dev/test from a seeded
    start. A group of 2n questions always gets n and n; a subtype of k gets
    floor(k/2) or ceil(k/2) in each split. Output keeps the input order.
    """
    rng = random.Random(seed)
    questions = list(questions)
    split_of: dict[str, str] = {}
    for group in GROUP_PREFIX:
        in_group = [q for q in questions if q.group == group]
        subtypes = list(dict.fromkeys(q.subtype for q in in_group))
        laid_out: list[Question] = []
        for subtype in subtypes:
            members = [q for q in in_group if q.subtype == subtype]
            rng.shuffle(members)
            laid_out.extend(members)
        start = rng.randrange(2)
        for i, q in enumerate(laid_out):
            split_of[q.id] = ("dev", "test")[(i + start) % 2]
    return [q.model_copy(update={"split": split_of[q.id]}) for q in questions]


def build(specs: dict[str, Any], ctx: ToolContext) -> list[Question]:
    """Every question of the spec file, with computed expectations and splits."""
    version = specs["eval_set_version"]
    questions = []
    for group in GROUP_PREFIX:
        for number, spec in enumerate(specs[group], start=1):
            questions.append(build_question(ctx, group, number, spec, version))
    return assign_splits(questions)


def to_jsonl(questions: Iterable[Question]) -> str:
    """One JSON object per line, UTF-8 text kept readable, LF line endings."""
    return "".join(
        json.dumps(q.model_dump(mode="json", exclude_none=True), ensure_ascii=False) + "\n"
        for q in questions
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--specs", type=Path, default=SPECS_PATH)
    parser.add_argument("--out", type=Path, default=QUESTIONS_PATH)
    args = parser.parse_args(argv)
    specs = yaml.safe_load(args.specs.read_text(encoding="utf-8"))
    questions = build(specs, default_context())
    args.out.write_text(to_jsonl(questions), encoding="utf-8", newline="\n")
    for group in GROUP_PREFIX:
        in_group = [q for q in questions if q.group == group]
        dev = sum(q.split == "dev" for q in in_group)
        print(f"{group}: {len(in_group)} ({dev} dev / {len(in_group) - dev} test)")
    print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
