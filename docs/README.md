# Documentation Index

Usage guide: [USAGE.md](USAGE.md)

The package was renamed from `vndiacritics` to `derhodes` on 2026-12-22. Dated reports and recorded results keep the old name.

## Synthesis Reports (Start Here)

| Date | Report | Scope |
| :--- | :--- | :--- |
| 2026-12-22 | [vietnamese-diacritic-restoration-study.md](reports/2026-12-22-vietnamese-diacritic-restoration-study.md) | Master scientific synthesis across all 3 eras (statistical -> trigram -> neural hybrid) |
| 2026-12-22 | [deployment-and-efficiency-analysis.md](reports/2026-12-22-deployment-and-efficiency-analysis.md) | Pareto frontier, memory anatomy, T4/CPU/M3 benchmarks, deployment matrix |

## Dated Reports by Era

### Era 3 — Neural Hybrid, Quantization & Option 6+/8a (Dec 2026)
- [2026-12-21-option6-plus-benchmark.md](reports/2026-12-21-option6-plus-benchmark.md) — Exp A (`T=1.8, lam=5`), Exp B (`marisa_trie + mmap`), Exp C/C2 (`TaggerV2-Refine`)
- [2026-12-21-option8-lightweight-benchmark.md](reports/2026-12-21-option8-lightweight-benchmark.md) — S1–S4 ablations (`fp16`/chunked CE, gating, `v4` pruning, `W8/W4`, CPU ONNX INT8) and Phase 2 one-shot matrix
- [2026-12-20-accuracy-goal-handoff.md](reports/2026-12-20-accuracy-goal-handoff.md) — Stage 1–3 progression reaching `>= 97.00%` across all four gold suites

### Era 2 — Holdout Dataset, Error Taxonomy & Trigram Decoder (Dec 2026)
- [2026-12-19-data-and-test-review.md](reports/2026-12-19-data-and-test-review.md) — Holdout split design, external eval, trigram + case-evidence tuning
- [2026-12-19-error-taxonomy.md](reports/2026-12-19-error-taxonomy.md) — 485-error breakdown, beam `K=10`, old-tone normalization

### Era 1 — Pure-Python Statistical Core & Corpus v2 (Oct 2026)
- [2026-10-26-single-corpus.md](reports/2026-10-26-single-corpus.md) — Unified register-balanced corpus (`v0.3.0`)
- [2026-10-25-runtime-storage.md](reports/2026-10-25-runtime-storage.md) — Gzip rebuild tables and trie storage
- [2026-10-25-number-context-fix.md](reports/2026-10-25-number-context-fix.md) — Smoothing fix for number-adjacent contexts
- [2026-10-25-corpus-v2.md](reports/2026-10-25-corpus-v2.md) — Multi-register Wikipedia + OpenSubtitles + legal corpus
- [2026-10-25-case-correction.md](reports/2026-10-25-case-correction.md) — Truecaser (`case="correct"`)
- [2026-10-23-typo-in-corpus.md](reports/2026-10-23-typo-in-corpus.md) · [2026-10-23-residual-error-recoverability.md](reports/2026-10-23-residual-error-recoverability.md) · [2026-10-23-number-context-root-cause.md](reports/2026-10-23-number-context-root-cause.md) · [2026-10-23-multi-source-consensus-typo.md](reports/2026-10-23-multi-source-consensus-typo.md) · [2026-10-23-failure-diagnosis.md](reports/2026-10-23-failure-diagnosis.md) · [2026-10-23-corpus-vs-algorithm.md](reports/2026-10-23-corpus-vs-algorithm.md) · [2026-10-23-corpus-cleaning-benchmark.md](reports/2026-10-23-corpus-cleaning-benchmark.md) · [2026-10-23-codebase-legacy-audit.md](reports/2026-10-23-codebase-legacy-audit.md) · [2026-10-23-bottleneck-analysis.md](reports/2026-10-23-bottleneck-analysis.md)
- [2026-10-22-vietnamese-diacritic-algorithm-research.md](reports/2026-10-22-vietnamese-diacritic-algorithm-research.md) · [2026-10-22-vietnamese-accent-python-reimplementation-plan.md](reports/2026-10-22-vietnamese-accent-python-reimplementation-plan.md) · [2026-10-22-benchmark-report.md](reports/2026-10-22-benchmark-report.md) · [2026-10-22-approach-comparison.md](reports/2026-10-22-approach-comparison.md)
