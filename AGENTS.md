# AGENTS.md — Repository Rules

## Architecture Invariants
- **Pure-Python Core:** `vndiacritics/` depends solely on `marisa-trie>=1.2`. Never import `torch`, `numpy`, or `onnxruntime` inside `vndiacritics/`.
- **Research Isolation:** Neural training, quantization, and heavy benchmark scripts live in `experiments/`. Canonical JSON outputs live in `results/`.
- **Single Rules File:** Record repo-specific conventions here only. Do not create `CLAUDE.md` or `GEMINI.md`.

## Evaluation & Holdout Discipline
- Tune hyperparameters and linear weights strictly on `ext-tune` (`external` minus 393 sentences overlapping `nrl`) using 5-fold sentence CV.
- Never tune on or inspect errors from `dev`, `test`, or `nrl`; grade them one-shot with `skipped == 0`.
- Every performance claim in docs or README must cite a measured result file in `results/` or `docs/reports/`.

## Data & Licensing Hygiene
- Never commit corpus text, tries, `*.pt`, `*.onnx`, or anything under `vndiacritics/data/`.
- Record pinned URLs, SHA-256 hashes, and license terms in `CORPORA.md`.
- Research corpus (`v4` / `lm_data`) adds FineWeb-2 (`vie_Latn`, ODC-By 1.0 + Common Crawl ToU) and remains strictly separate from the shipped pure-Python `v2` corpus.

## Verification Commands
```bash
.venv/bin/ruff check vndiacritics tests bench experiments
.venv/bin/ruff format --check vndiacritics tests bench experiments
.venv/bin/pytest -q tests
```
