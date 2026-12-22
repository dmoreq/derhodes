# Evaluation

This document reports the accuracy of deRhodes 0.4.0 in its shipped configuration. Every figure comes from a recorded result file, named in the section that uses it.

## 1. Evaluation sets

| Set | Source | Sentences | Tokens | Use |
|---|---|---:|---:|---|
| `dev` | Wikipedia, legal documents, subtitles | 3,000 | 55,399 | Development check |
| `test` | Same sources, different documents | 3,000 | 54,661 | Report only |
| `external` | Tatoeba, UD_Vietnamese-VTB | 3,000 | 41,669 | Source shift |
| `ext-tune` | `external` without the 393 sentences shared with `nrl` | 2,607 | 35,646 | Parameter selection |
| `nrl` | `nrl-ai/vn-diacritic-eval`, four splits as published | 1,227 | 19,534 | Public benchmark |

`dev` and `test` form the `vndiacritics-holdout` v1.1 dataset. Its [dataset card](../dataset/README.md) describes the construction. [CORPORA.md](../CORPORA.md) lists versions, licenses and checksums for all sets.

## 2. Protocol

**Split.** Licensed training sources are split by document before counting: 2% for `test`, 2% for `dev`, and the rest for training. The 2017 news tables have no raw text, so they cannot be split.

**Decontamination.** A sentence is removed from `dev`, `test` and `external` if it also occurs in the training text. `nrl` is kept as published so that results stay comparable. 18 of its sentences occur in the training text.

**Input.** All marks are removed from the reference text, and letter case is kept.

**Metric.** Strict token accuracy is the share of whitespace-delimited tokens that match the reference exactly, ignoring case. An alternative valid spelling counts as an error. A sentence whose token count changes is counted as skipped; no set has skipped sentences. The grader is [`derhodes/eval.py`](../derhodes/eval.py).

**Uncertainty.** Brackets give 95% bootstrap intervals over sentences (2,000 resamples, seed 1), a method that Koehn (2004) describes for machine translation. Errors cluster within sentences, so a token-level interval would be too narrow.

## 3. Results

Source: `bench/holdout_{dev,test,external,nrl}.json`.

| Set | Token accuracy | Sentence accuracy |
|---|---:|---:|
| `dev` | 97.55% [97.38, 97.72] | 71.9% |
| `test` | **97.44%** [97.26, 97.62] | 71.6% |
| `external` | 94.39% [94.08, 94.69] | 60.1% |
| `nrl` | **93.96%** [93.50, 94.39] | 51.4% |

### By register

| Set | Register | Tokens | Token accuracy | Sentence accuracy |
|---|---|---:|---:|---:|
| `test` | Official and legal | 24,757 | 98.67% [98.48, 98.85] | 77.2% |
| `test` | Encyclopedic (Wikipedia) | 19,663 | 96.62% [96.27, 96.96] | 64.4% |
| `test` | Conversational (subtitles) | 10,241 | 96.05% [95.57, 96.53] | 73.1% |
| `external` | Conversational (Tatoeba) | 14,801 | 97.24% [96.91, 97.55] | 79.8% |
| `external` | News and narrative (UD-VTB) | 26,868 | 92.82% [92.40, 93.24] | 40.4% |

Accuracy differs more between registers than between `dev` and `test`. UD-VTB is the hardest source: its sentences are longer, and it contains many names of people in stories.

### Case restoration

With lowercase input and case-sensitive grading, `case="correct"` reaches 91.38% on 40 sentences written for this purpose (603 tokens). Copying the input case reaches 79.10%. The sample is small, so treat the result as indicative. Source: [`cased_eval.json`](../results/2026-12-22_docs/cased_eval.json).

## 4. Comparison with public models

Figures for the other systems are quoted from the [`nrl-ai/vn-diacritic-vit5-base`](https://huggingface.co/nrl-ai/vn-diacritic-vit5-base) model card. We did not run those systems. The two `nrl-ai` models are fine-tuned from ViT5 (Phan et al., 2022) and BARTpho (Tran et al., 2021).

| System | Parameters | `formal_72` | `business_55` | `conversational_300` | `literary_800` |
|---|---:|---:|---:|---:|---:|
| `nrl-ai/vn-diacritic-vit5-base` | 220 M | **99.52** | 96.14 | 94.16 | 89.97 |
| `Toshiiiii1/..._5th` | 200 M | 98.14 | **97.81** | 93.94 | 89.40 |
| `nrl-ai/vn-diacritic-small` | 115 M | 91.51 | 94.44 | 90.68 | 86.33 |
| deRhodes 0.4.0 | none (count tables) | 98.95 | 97.68 | **95.64** | **92.65** |

The comparison is approximate for three reasons:

- **Metric.** The model card reports word accuracy after Unicode and punctuation normalization. deRhodes is graded with the stricter metric in section 2.
- **Sample size.** `business_55` has 777 tokens, and the 95% interval for deRhodes is 96.40 to 98.72. The differences between the leading systems on this split are not meaningful.
- **Selection.** `nrl` influenced one design decision (section 7).

## 5. Ablation

Each row adds one component to the row above.

| Configuration | `dev` | `test` | `external` | `nrl` |
|---|---:|---:|---:|---:|
| Input unchanged | 17.26% | 17.30% | 14.90% | 20.95% |
| Most frequent form of each syllable | 74.85% | 74.77% | 71.19% | 73.73% |
| Bigram decoder | 95.56% | 95.53% | 92.02% | 91.78% |
| + trigram table | 97.08% | 97.10% | 93.61% | 93.00% |
| + restart after unknown words, case evidence | 97.41% | 97.32% | 94.03% | 93.67% |
| + tuned penalty and trigram weight | 97.48% | 97.39% | 94.30% | 93.85% |
| + bonus for attested trigrams (shipped) | **97.55%** | **97.44%** | **94.39%** | **93.96%** |

Word context accounts for most of the gain over the unigram baseline. The trigram table adds 1.2 to 1.6 points on every set. Sources: `bench/holdout_*_{identity,unigram}.json` for the baselines, and the [data and test review](reports/2026-12-19-data-and-test-review.md), sections 4.4 to 4.8, for the intermediate rows.

## 6. Error analysis

The 1,843 errors on `ext-tune` divide as follows. Errors on `dev`, `test` and `nrl` are not inspected, which keeps these sets usable. Source: [`error_families_ext_tune.json`](../results/2026-12-22_docs/error_families_ext_tune.json).

| Error type | Errors | Share |
|---|---:|---:|
| Wrong mark on the right base letters | 1,248 | 67.7% |
| Mark added to a word without marks | 253 | 13.7% |
| Mark missing | 229 | 12.4% |
| Confusion of `d` and `đ` | 113 | 6.1% |

Capitalized words inside a sentence, mostly names, account for 193 errors (10.5%). The most frequent confusions are `tom` read as `tôm` (21), `thư` as `thủ` (20), `nhu` as `như` (16), `cô` as `có` (13) and `chị` as `chỉ` (12).

An earlier configuration was analysed for the cause of its errors on a similar tuning set. In 90.1% of the wrong tokens the model preferred the wrong sequence, and in 9.8% the correct form was not among the 10 candidates. The search itself caused none. Better scoring, not a wider search, is therefore the main route to higher accuracy.

## 7. Threats to validity

- **`external` is not independent of tuning.** Decoder settings were selected on `ext-tune`, which holds 2,607 of its 3,000 sentences. Its accuracy is probably optimistic.
- **`nrl` is not fully untouched.** The restart rule was chosen over an alternative by comparing results on `nrl`. Some settings were also first selected while 393 sentences of `nrl` were still in the tuning set. A repeated sweep without them confirmed the same values. Repeated use of a test set can make results optimistic (Recht et al., 2019).
- **`external` and `nrl` overlap.** They share 393 sentences, so their results do not count as two independent confirmations.
- **`test` shares its sources with training.** It measures accuracy on new documents, not on new sources. `external` and `nrl` are better guides for unfamiliar text.
- **The 2017 news tables could not be checked for overlap at document level.** They contain no raw text.
- **References were not corrected by hand.** Typing errors in the source text count against the system.
- **Only fully unaccented input was tested.** Partly accented text and typing errors were not.

## 8. Runtime

Measured on `dev` with an Apple M3 and Python 3.13.7, in one process, with other desktop applications open. Source: [`runtime.json`](../results/2026-12-22_docs/runtime.json).

| Quantity | Value |
|---|---:|
| Throughput, median of 3 runs | 383 sentences/s (range 344 to 418) |
| Latency per sentence, p50 / p95 | 2.22 ms / 5.83 ms |
| Load time | 7.2 s |
| Peak memory | 1.2 GB |
| First `case="correct"` call | 6.1 s |
| Peak memory after that call | 2.4 GB |

## 9. Reproduction

```bash
./scripts/fetch_corpus.sh
python bench/holdout_eval.py --split dev        # also: external, nrl
python bench/holdout_eval.py --split test       # once per release
python bench/cased_eval.py
PYTHONPATH=. python results/2026-12-22_docs/error_families.py
PYTHONPATH=. python results/2026-12-22_docs/runtime.py
```

`tests/test_accuracy_gate.py` fails if accuracy on `dev`, `external` or `nrl` falls below the lower bound of its interval.

## References

- P. Koehn (2004). [Statistical significance tests for machine translation evaluation](https://aclanthology.org/W04-3250/). *EMNLP*.
- L. Phan, H. Tran, H. Nguyen and T. H. Trinh (2022). [ViT5: Pretrained text-to-text Transformer for Vietnamese language generation](https://aclanthology.org/2022.naacl-srw.18/). *NAACL Student Research Workshop*.
- B. Recht, R. Roelofs, L. Schmidt and V. Shankar (2019). [Do ImageNet classifiers generalize to ImageNet?](https://arxiv.org/abs/1902.10811). *ICML*.
- N. L. Tran, D. M. Le and D. Q. Nguyen (2021). [BARTpho: Pre-trained sequence-to-sequence models for Vietnamese](https://arxiv.org/abs/2109.09701). *arXiv*.
