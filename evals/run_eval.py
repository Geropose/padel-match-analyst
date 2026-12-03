"""Run a system over the eval set and write the run to ``evals/runs/<run_id>/``.

    python -m evals.run_eval --system always_abstain --split dev
    python -m evals.run_eval --system llm_no_tools --split dev --provider ollama
    python -m evals.run_eval --system agent --split dev

Writes ``raw.jsonl`` (every turn as returned), ``scored.jsonl`` (verdicts per
question) and ``summary.json`` (metrics with 95 % Wilson intervals, plus git
sha, model, split, date and the eval set hash). Iterate on dev; the test split
runs once per reported version and needs ``--confirm-test``.

    python -m evals.run_eval --rescore evals/runs/<run_id>

re-scores a saved run from its ``raw.jsonl`` with the current scoring code,
without calling the system again (scoring changes never need a new LLM run).
"""

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.baselines import AlwaysAbstain, LlmNoTools
from evals.build_questions import default_context
from evals.harness import Interaction, System, Turn, run_question
from evals.questions import EVALS_DIR, QUESTIONS_PATH, eval_set_hash, load_questions
from evals.scoring import Scored, score, summarize
from padel_analyst.agent import tracing

RUNS_DIR = EVALS_DIR / "runs"
SYSTEMS = ("always_abstain", "llm_no_tools", "agent")


def git_sha() -> str:
    """Short sha of HEAD, with ``-dirty`` when tracked files have uncommitted changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def make_system(name: str, provider: str | None, model: str | None) -> System:
    """Build a system by name. LLM systems resolve provider/model like the agent does."""
    if name == "always_abstain":
        return AlwaysAbstain()
    if name == "llm_no_tools":
        from padel_analyst.agent.models import get_chat_model, model_spec

        spec = model_spec(provider, model)
        return LlmNoTools(get_chat_model(spec, json_output=True), spec.label)
    if name == "agent":
        from evals.agent_system import AgentSystem
        from padel_analyst.agent.models import get_chat_model, model_spec

        spec = model_spec(provider, model)
        return AgentSystem(get_chat_model(spec), spec.label)
    raise ValueError(f"unknown system {name!r}; choose one of {SYSTEMS}")


def run(
    system: System, split: str, run_id: str, limit: int | None = None
) -> tuple[list[Interaction], list[Scored], dict[str, Any]]:
    """Ask every question of ``split`` and score the answers."""
    ctx = default_context()
    questions = load_questions(QUESTIONS_PATH, split)[:limit]
    interactions = []
    for i, q in enumerate(questions, start=1):
        interactions.append(run_question(system, q, run_id))
        print(f"  [{i}/{len(questions)}] {q.id} -> {interactions[-1].turns[-1].action}", flush=True)
    scored = [score(x, ctx) for x in interactions]
    summary = summarize(scored, getattr(system, "model_label", None))
    return interactions, scored, summary


def write_run(
    out_dir: Path,
    interactions: list[Interaction],
    scored: list[Scored],
    summary: dict[str, Any],
) -> None:
    """The three run files, UTF-8 with readable Spanish text."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "raw.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for x in interactions:
            turns = [t.model_dump(mode="json") for t in x.turns]
            f.write(json.dumps({"id": x.question.id, "turns": turns}, ensure_ascii=False) + "\n")
    with (out_dir / "scored.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for s in scored:
            f.write(json.dumps(s.model_dump(mode="json"), ensure_ascii=False) + "\n")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def rescore(run_dir: Path) -> dict[str, Any]:
    """Re-score ``run_dir`` in place from its raw turns; returns the new summary.

    Run metadata is kept; ``rescored`` records when and with which code.
    """
    old = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    questions = {q.id: q for q in load_questions(QUESTIONS_PATH)}
    interactions = []
    for line in (run_dir / "raw.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        turns = [Turn.model_validate(t) for t in record["turns"]]
        interactions.append(Interaction(questions[record["id"]], turns))
    scored = [score(x, default_context()) for x in interactions]
    run_meta = old["run"] | {
        "rescored": {
            "utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_sha": git_sha(),
        }
    }
    summary = {"run": run_meta, **summarize(scored, run_meta["model"])}
    write_run(run_dir, interactions, scored, summary)
    return summary


def trace_tags(run_meta: dict[str, Any]) -> dict[str, Any]:
    """Langfuse attributes of a run: the git sha as version, and filterable tags.

    Every trace of the run carries them, so two runs (or two versions) can be
    compared in Langfuse. The thread id, which includes the question id, is the
    session.
    """
    keys = ("run_id", "system", "split", "model", "eval_set_hash")
    return {
        "version": run_meta["git_sha"],
        "tags": [f"{k.removesuffix('_id')}:{run_meta[k]}" for k in keys[:4]],
        "metadata": {k: str(run_meta[k]) for k in keys},
    }


def format_summary(summary: dict[str, Any]) -> str:
    """Headline and secondary rates as ``k/n  rate  [ci]`` lines."""
    lines = [f"run {summary['run']['run_id']}  ({summary['questions']} questions)"]
    for section in ("headline", "secondary"):
        lines.append(f"{section}:")
        for name, r in summary[section].items():
            if r["n"] == 0:
                lines.append(f"  {name:30s} {'-':>7s}")
                continue
            low, high = r["ci95"]
            lines.append(
                f"  {name:30s} {r['k']:>3d}/{r['n']:<3d} {r['rate']:6.1%}  [{low:.0%}, {high:.0%}]"
            )
    lines.append(f"errors: {summary['errors']}  latency p50/p95: {summary['latency_s']}")
    lines.append(f"tokens: {summary['tokens']}  cost_usd: {summary['cost_usd']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--system", choices=SYSTEMS)
    parser.add_argument("--rescore", type=Path, help="re-score a saved run directory")
    parser.add_argument("--split", default="dev", choices=("dev", "test", "all"))
    parser.add_argument("--provider", help="ollama or gemini (default: PADEL_LLM_PROVIDER)")
    parser.add_argument("--model", help="model id (default: PADEL_LLM_MODEL)")
    parser.add_argument("--limit", type=int, help="only the first N questions (smoke test)")
    parser.add_argument("--confirm-test", action="store_true", help="required for test/all")
    parser.add_argument("--out", type=Path, default=RUNS_DIR)
    args = parser.parse_args(argv)
    if args.rescore:
        print(format_summary(rescore(args.rescore)))
        return 0
    if args.system is None:
        parser.error("--system is required (or --rescore)")
    if args.split != "dev" and not args.confirm_test:
        parser.error("the test split runs once per reported version: pass --confirm-test")

    system = make_system(args.system, args.provider, args.model)
    started = datetime.now(UTC)
    run_id = f"{started:%Y%m%dT%H%M%SZ}-{args.system}-{args.split}"
    print(f"run {run_id}")
    run_meta = {
        "run_id": run_id,
        "system": args.system,
        "model": getattr(system, "model_label", None),
        "split": args.split,
        "limit": args.limit,
        "started_utc": started.isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "eval_set_hash": eval_set_hash(),
        "traced": tracing.tracing_enabled(),
    }
    with tracing.trace_attributes(**trace_tags(run_meta)):
        interactions, scored, summary = run(system, args.split, run_id, args.limit)
    tracing.flush()
    summary = {"run": run_meta, **summary}
    write_run(args.out / run_id, interactions, scored, summary)
    print(format_summary(summary))
    print(f"written to {args.out / run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
