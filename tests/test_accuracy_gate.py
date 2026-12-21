"""Accuracy gates, measured on the shipped register-balanced corpus built from the
train split only (docs/reports/2026-12-19-data-and-test-review.md). Every threshold
sits at the lower 95% sentence-bootstrap bound: a change must lose more than
sampling noise to fail.

The public nrl-ai/vn-diacritic-eval gold is graded through two tokenisations,
because they answer different questions:

- `split_sentences` (normalise then split): the package's own pipeline.
- bare line split: punctuation stays attached, the harsher case.

Both must clear the threshold; a change that helps one and hurts the other is a bug,
not a gain.

The held-out dev gate grades `eval_dev.txt` (scripts/make_eval.py). It is the one
gold no tuning has touched, besides `eval_test.txt`, which CI never reads: test is
graded once per release with bench/holdout_eval.py --split test. The external gate
grades `eval_external.txt` (scripts/make_external_eval.py): sources the tables never used.
The trigram blend (trigram_k, state beam, min-count), the case-evidence weights,
unk_scale, trigram_weight and trigram_hit_bonus were chosen on external minus its 393 sentences shared with
nrl-ai (24 Tatoeba, 369 UD-VTB = literary_800). The restart prior
was chosen over a punctuation bridge after both were graded on nrl-ai, so nrl-ai is
no longer fully untouched (docs/reports/2026-12-19-data-and-test-review.md, 4.5).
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
EVAL_DEV = ROOT / "vndiacritics" / "data" / "eval_dev.txt"
EVAL_EXTERNAL = ROOT / "vndiacritics" / "data" / "eval_external.txt"
EVAL_NRL = ROOT / "vndiacritics" / "data" / "eval_nrl.txt"


@pytest.fixture(scope="module")
def model():
    from vndiacritics.model import Model

    return Model.load()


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


def _need(path: Path) -> None:
    if not path.exists():
        pytest.skip(f"{path.name} not built; run ./scripts/fetch_corpus.sh")


def test_nrl_split_pipeline(model):
    """nrl-ai/vn-diacritic-eval, 4 splits as published: 93.96% [93.50, 94.39]."""
    _need(EVAL_NRL)
    r = _grade_registers(model, EVAL_NRL)
    assert r.skipped == 0
    assert r.total == 19_534
    assert r.accuracy >= 0.9350


def test_nrl_reference_pipeline(model):
    _need(EVAL_NRL)
    r = _grade_lines(model, EVAL_NRL)
    assert r.skipped == 0
    assert r.accuracy >= 0.9350


def test_held_out_dev(model):
    """Train-split tables on held-out documents: 97.55% [97.38, 97.72], 55,399 tokens.

    The threshold sits at the lower 95% bound: a change must lose more than
    sampling noise to fail.
    """
    _need(EVAL_DEV)
    r = _grade_registers(model, EVAL_DEV)
    assert r.skipped == 0
    assert r.total > 50_000
    assert r.accuracy >= 0.9738


def test_external(model):
    """Sources the tables never used (Tatoeba, UD-VTB): 94.39% [94.08, 94.69], 41,669 tokens.

    Threshold at the lower 95% bound, as for dev. trigram_k was chosen on it (see
    the module docstring), so this gate guards against regressions only.
    """
    _need(EVAL_EXTERNAL)
    r = _grade_registers(model, EVAL_EXTERNAL)
    assert r.skipped == 0
    assert r.total > 40_000
    assert r.accuracy >= 0.9408


def _grade_registers(model, path: Path):
    """One sentence per line, graded as bench/holdout_eval.py grades it."""
    from vndiacritics.eval import read_registers, score
    from vndiacritics.normalize import strip_accent_keep_case

    regs = read_registers(path.read_text(encoding="utf-8"))
    gold = [g for lines in regs.values() for g in lines]
    return score(gold, [model.restore(strip_accent_keep_case(g)) for g in gold])
