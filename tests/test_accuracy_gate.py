"""Accuracy gates. Two tokenisations are pinned because they answer different questions:

- `split_sentences` (normalise then split): the package's own pipeline, 8995 tokens.
- bare line split: the reference measurement's pipeline, 9085 tokens.

Both must clear the threshold; a change that helps one and hurts the other is a bug,
not a gain. Thresholds measured on the shipped register-balanced corpus, built from
the train split only (docs/reports/2026-12-19-data-and-test-review.md).

The held-out dev gate grades `eval_dev.txt` (scripts/make_eval.py). It is the one
gold no tuning has touched, besides `eval_test.txt`, which CI never reads: test is
graded once per release with bench/holdout_eval.py --split test. The external gate
grades `eval_external.txt` (scripts/make_external_eval.py): sources the tables never used.
"""

import os
from pathlib import Path

import pytest

# Anchor to the repo root so the gates run no matter where pytest is invoked from.
CORPUS = Path(__file__).resolve().parents[1] / "vndiacritics" / "data" / "uni.tsv"

# CI sets VNDIACRITICS_REQUIRE_CORPUS=1 so a missing corpus fails the run instead of
# silently skipping the most valuable tests. Locally, absence just skips.
if os.environ.get("VNDIACRITICS_REQUIRE_CORPUS") == "1" and not CORPUS.exists():

    def test_corpus_recovered() -> None:
        pytest.fail(
            f"VNDIACRITICS_REQUIRE_CORPUS=1 but corpus is missing at {CORPUS}; run ./scripts/fetch_corpus.sh"
        )

else:
    pytestmark = pytest.mark.skipif(not CORPUS.exists(), reason="corpus not recovered")

ROOT = Path(__file__).resolve().parents[1]
IN_DOMAIN = ROOT / "vndiacritics" / "data" / "in_domain.txt"
OUT_DOMAIN = ROOT / "bench" / "data" / "diacritic_eval_v0.txt"
EVAL_DEV = ROOT / "vndiacritics" / "data" / "eval_dev.txt"
EVAL_EXTERNAL = ROOT / "vndiacritics" / "data" / "eval_external.txt"


@pytest.fixture(scope="module")
def model():
    from vndiacritics.model import Model

    return Model.load()


def _grade_split(model, gold_path):
    from vndiacritics.eval import read_gold, score
    from vndiacritics.normalize import strip_accent_keep_case

    gold = read_gold(Path(gold_path).read_text(encoding="utf-8"))
    pred = [model.restore(strip_accent_keep_case(g)) for g in gold]
    return score(gold, pred)


def _grade_lines(model, gold_path):
    """Reference pipeline: split on newlines, no punctuation normalisation."""
    from vndiacritics.eval import score
    from vndiacritics.normalize import nfc, strip_accent_keep_case

    lines = [
        nfc(s.strip())
        for s in Path(gold_path).read_text(encoding="utf-8").split("\n")
        if s.strip() and not s.strip().startswith("#")
    ]
    pred = [model.restore(strip_accent_keep_case(g)) for g in lines]
    return score(lines, pred)


def test_in_domain_split_pipeline(model):
    r = _grade_split(model, IN_DOMAIN)
    assert r.skipped == 0
    assert r.total == 8995
    assert r.accuracy >= 0.9510  # measured 95.21% on the train-split mixture


def test_in_domain_reference_pipeline(model):
    """Line-split: 95.26% on the train-split mixture."""
    r = _grade_lines(model, IN_DOMAIN)
    assert r.skipped == 0
    assert r.total == 9085
    assert r.accuracy >= 0.9510  # measured 95.26%


def test_out_of_domain_split_pipeline(model):
    r = _grade_split(model, OUT_DOMAIN)
    assert r.skipped == 0
    assert r.total == 777  # comment lines are not gold (read_gold)
    assert r.accuracy >= 0.9590  # measured 96.01% (746/777)


def test_out_of_domain_reference_pipeline(model):
    """Line-split keeps punctuation attached, which is the harsher case: 96.01%."""
    r = _grade_lines(model, OUT_DOMAIN)
    assert r.skipped == 0
    assert r.accuracy >= 0.9590  # measured 96.01% (746/777)


def test_held_out_dev(model):
    """Train-split tables on held-out documents: 95.57% [95.32, 95.80], 55,395 tokens.

    The threshold sits at the lower 95% bound: a change must lose more than
    sampling noise to fail.
    """
    if not EVAL_DEV.exists():
        pytest.skip("eval_dev.txt not built; run ./scripts/fetch_corpus.sh")
    r = _grade_registers(model, EVAL_DEV)
    assert r.skipped == 0
    assert r.total > 50_000
    assert r.accuracy >= 0.9532


def test_external(model):
    """Sources the tables never used (Tatoeba, UD-VTB): 92.02% [91.65, 92.37], 41,669 tokens.

    Threshold at the lower 95% bound, as for dev. Not a tuning target.
    """
    if not EVAL_EXTERNAL.exists():
        pytest.skip("eval_external.txt not built; run scripts/make_external_eval.py")
    r = _grade_registers(model, EVAL_EXTERNAL)
    assert r.skipped == 0
    assert r.total > 40_000
    assert r.accuracy >= 0.9165


def _grade_registers(model, path: Path):
    """One sentence per line, graded as bench/holdout_eval.py grades it."""
    from vndiacritics.eval import read_registers, score
    from vndiacritics.normalize import strip_accent_keep_case

    regs = read_registers(path.read_text(encoding="utf-8"))
    gold = [g for lines in regs.values() for g in lines]
    return score(gold, [model.restore(strip_accent_keep_case(g)) for g in gold])
