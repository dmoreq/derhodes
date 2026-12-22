# Archived analysis scripts

These scripts produced the figures in the [archived reports](../../docs/reports/archive/README.md). They are kept as a record and are not maintained.

Many of them use private members of `Restorer` that have since changed, or data files that have been removed. Expect to edit them before they run. A script that no longer runs does not invalidate its report, which describes the state at its commit.

| Script | Report |
|---|---|
| `accuracy_vs_order.py` | [2026-10-22-approach-comparison.md](../../docs/reports/archive/2026-10-22-approach-comparison.md) (n-gram order sweep) |
| `benchmark.py` | [2026-10-22-benchmark-report.md](../../docs/reports/archive/2026-10-22-benchmark-report.md) (superseded by `bench/baseline.py`) |
| `corpus_quality.py` | [2026-10-23-corpus-vs-algorithm.md](../../docs/reports/archive/2026-10-23-corpus-vs-algorithm.md) |
| `count_dp_work.py` | [2026-10-23-bottleneck-analysis.md](../../docs/reports/archive/2026-10-23-bottleneck-analysis.md) |
| `diagnose_failures.py` | [2026-10-23-failure-diagnosis.md](../../docs/reports/archive/2026-10-23-failure-diagnosis.md) |
| `foreign_guard.py` | [2026-10-23-residual-error-recoverability.md](../../docs/reports/archive/2026-10-23-residual-error-recoverability.md) |
| `levers.py` | [2026-10-23-bottleneck-analysis.md](../../docs/reports/archive/2026-10-23-bottleneck-analysis.md) |
| `measure_ngram.py` | [2026-10-22-approach-comparison.md](../../docs/reports/archive/2026-10-22-approach-comparison.md) (memory/latency) |
| `probe_miss_rule.py` | [2026-10-23-bottleneck-analysis.md](../../docs/reports/archive/2026-10-23-bottleneck-analysis.md) (refuted hypothesis) |
| `profile_bottleneck.py` | [2026-10-23-bottleneck-analysis.md](../../docs/reports/archive/2026-10-23-bottleneck-analysis.md) |
| `recoverable.py` | [2026-10-23-residual-error-recoverability.md](../../docs/reports/archive/2026-10-23-residual-error-recoverability.md) |
| `skip_threshold.py` | [2026-10-23-failure-diagnosis.md](../../docs/reports/archive/2026-10-23-failure-diagnosis.md) (threshold sweep) |
| `test_fixes.py` | [2026-10-23-failure-diagnosis.md](../../docs/reports/archive/2026-10-23-failure-diagnosis.md) |
| `typo_audit.py` | [2026-10-23-typo-in-corpus.md](../../docs/reports/archive/2026-10-23-typo-in-corpus.md) |
| `typo_detect.py` | [2026-10-23-multi-source-consensus-typo.md](../../docs/reports/archive/2026-10-23-multi-source-consensus-typo.md) |

`accuracy_vs_order.py` and `measure_ngram.py` read the 2017 news tables from the directory in the environment variable `NEWS_TABLES_DIR`.

The maintained scripts are in [bench/](..): `holdout_eval.py`, `baseline.py`, `cased_eval.py`, `ab_confidence.py` and `error_taxonomy.py`.
