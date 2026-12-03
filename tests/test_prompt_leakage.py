"""No prompt may contain wording from the eval set.

Prompt examples copied from questions (or scripted replies) would hand the
model the answer key and inflate every result, test split included. Checked
two ways: every quoted example in a prompt, and every run of 4 words.
"""

import re
import unicodedata

import pytest

from evals.questions import load_questions
from padel_analyst.agent.prompts import ALL_RULES

NGRAM = 4


def _words(text: str) -> list[str]:
    plain = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+", plain)


def _ngrams(text: str) -> set[tuple[str, ...]]:
    words = _words(text)
    return {tuple(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1)}


def _eval_texts() -> list[str]:
    texts = []
    for q in load_questions():
        texts.append(q.question)
        if q.expected.reply:
            texts.append(q.expected.reply)
    return texts


EVAL_TEXT = " | ".join(" ".join(_words(t)) for t in _eval_texts())
EVAL_NGRAMS = set().union(*(_ngrams(t) for t in _eval_texts()))


@pytest.mark.parametrize("rules", ALL_RULES, ids=lambda r: r[:30])
def test_quoted_examples_are_not_eval_wording(rules: str) -> None:
    for quoted in re.findall(r'"([^"]+)"', rules):
        words = " ".join(_words(quoted))
        if len(words.split()) >= 2:  # single words ("quién", "metric") are vocabulary
            assert f" {words} " not in f" {EVAL_TEXT} ", f"prompt example {quoted!r} is eval text"


@pytest.mark.parametrize("rules", ALL_RULES, ids=lambda r: r[:30])
def test_no_four_word_overlap_with_the_eval(rules: str) -> None:
    shared = _ngrams(rules) & EVAL_NGRAMS
    assert not shared, f"prompt shares eval wording: {sorted(' '.join(g) for g in shared)}"


def test_the_check_would_catch_a_leak() -> None:
    leaked = "Si dice el de la derecha, preguntá."
    assert _ngrams(leaked) & EVAL_NGRAMS
