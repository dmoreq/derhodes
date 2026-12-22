# Documentation

## Guides

| Document | Content |
|---|---|
| [USAGE.md](USAGE.md) | API, command line, behaviour and known errors |
| [METHOD.md](METHOD.md) | Decoder, smoothing, truecaser and parameters |
| [EVALUATION.md](EVALUATION.md) | Data sets, protocol, results and threats to validity |
| [CORPORA.md](../CORPORA.md) | Data sources, licenses, splits and checksums |
| [Dataset card](../dataset/README.md) | The `vndiacritics-holdout` v1.1 benchmark |

## Research reports

Start with the two synthesis reports from 2026-12-22. The others give the detailed record behind them.

| Date | Report | Content |
|---|---|---|
| 2026-12-22 | [Restoration study](reports/2026-12-22-vietnamese-diacritic-restoration-study.md) | N-gram and neural systems, ablations, comparison with public models |
| 2026-12-22 | [Efficiency analysis](reports/2026-12-22-deployment-and-efficiency-analysis.md) | Latency, memory and disk size on three platforms |
| 2026-12-21 | [Option 6+](reports/2026-12-21-option6-plus-benchmark.md) | Tagger with n-gram search, memory-mapped index |
| 2026-12-21 | [Option 8](reports/2026-12-21-option8-lightweight-benchmark.md) | Precision, gating, table pruning and quantization |
| 2026-12-20 | [Accuracy record](reports/2026-12-20-accuracy-goal-handoff.md) | Stages 1 to 3 of the neural experiments |
| 2026-12-19 | [Data and test review](reports/2026-12-19-data-and-test-review.md) | Held-out split, external sets, trigram decoder and tuning |
| 2026-12-19 | [Error taxonomy](reports/2026-12-19-error-taxonomy.md) | Error classes of version 0.3.1 |

Reports from October 2026 are in the [archive](reports/archive/README.md).

The package was renamed from `vndiacritics` to `derhodes` on 2026-12-22. Reports from before that date, and recorded results, keep the old name.
