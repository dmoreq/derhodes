# Contributing to deRhodes

Bug reports, error examples and pull requests are welcome. For a wrong restoration, please open an [issue](https://github.com/dmoreq/derhodes/issues) with the input, the output and the expected text.

## Setup

```bash
git clone https://github.com/dmoreq/derhodes.git
cd derhodes
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
./scripts/fetch_corpus.sh   # about 3 GB of downloads, 40 minutes or longer
pre-commit install          # optional
```

Tests that need the corpus are skipped if it has not been built. Set `DERHODES_REQUIRE_CORPUS=1` to make them fail instead.

## Workflow

1. Create a branch from `main`.
2. Run the tests for the code you change, for example `pytest tests/test_restore.py -q`.
3. Check style with `ruff check .` and `ruff format .`.
4. Open a pull request that states what changed and how you verified it.

If a change moves an accuracy gate in `tests/test_accuracy_gate.py`, measure again with `bench/holdout_eval.py`. Update the gate, the result file and the documents in the same pull request.

## Rules for evaluation

- **Tune on `ext-tune` only**, with 5-fold cross-validation over sentences.
- **Do not tune on `dev`, `test` or `nrl`, and do not inspect their errors.** Grade `test` once per release.
- **Give a source for every performance claim.** Name a result file in `bench/` or `results/`, or a dated report in `docs/reports/`.
- **Do not simplify code marked "must not be cleaned up"** in `derhodes/restore.py` without measuring the effect.

[EVALUATION.md](docs/EVALUATION.md) defines the sets and the protocol.

## Rules for data

Never commit corpus text, tables, model weights or anything under `derhodes/data/`. Before you propose a new source, check its license and record it in [CORPORA.md](CORPORA.md).
