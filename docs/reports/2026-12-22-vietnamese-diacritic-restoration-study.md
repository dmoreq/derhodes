# Vietnamese diacritic restoration: from n-gram decoding to compact neural rescoring

**Date**: 2026-12-22\
**Scope**: deRhodes 0.4.0 and the research models in [experiments/](../../experiments/README.md)\
**Data**: [results/2026-12-21_opt6_opt8/](../../results/README.md)

## Abstract

We study the restoration of diacritics in Vietnamese text under strict token accuracy. The baseline is the n-gram decoder shipped in deRhodes, which reaches 97.44% on held-out documents (`test`) and 93.96% on the public `nrl-ai/vn-diacritic-eval` benchmark (`nrl`). We combine it with a bidirectional tagger and with left-to-right and right-to-left language models trained on decontaminated text.

- **Largest system.** A five-model ensemble (Stage 3, 667 MB) reaches 98.76% on `test`, 97.65% on `external` and 97.16% on `nrl`. It is the most accurate system on `external` only; smaller systems match it on `test` and `nrl`.
- **Compact model.** A 4-bit configuration without the largest models (8a-Compact, 69.8 MB) reaches 98.64% on `test` and 97.10% on `nrl`.
- **Local use.** The tagger with n-gram search and no language model (Option 6+, 83.0 MB) reaches 96.95% on `nrl` with a median latency of 7.74 ms per sentence on an Apple M3.

Most of the gain over the n-gram decoder comes from the tagger. The largest language model adds only 0.02 points in cross-validation.

## 1. Introduction

Vietnamese is often typed without diacritics, and many unaccented syllables have several accented readings. An n-gram decoder uses only the nearest words to choose between them. This study asks two questions:

1. How much accuracy do neural models with wider context add to the n-gram decoder?
2. How small and fast can such a system be without losing that accuracy?

[METHOD.md](../METHOD.md) specifies the n-gram decoder. The [efficiency analysis](2026-12-22-deployment-and-efficiency-analysis.md) covers latency and memory in detail.

### 1.1 Related work

**Vietnamese.** Nguyen et al. (2012) treat the task as sequence tagging with conditional random fields and support vector machines. Luu and Yamamoto (2012) classify each position separately. Pham et al. (2017) compare phrase-based and neural machine translation. Nga et al. (2019) combine convolutional and recurrent layers. Dang and Nguyen (2020) use a Transformer decoder with a penalty layer that limits the diacritics allowed for each character. Our tagger applies a similar limit to whole syllables: it scores only the accented forms of the input syllable.

**Other languages.** Náplava et al. (2018) combine a bidirectional recurrent network with a language model, a structure close to ours. Náplava et al. (2021) use BERT and find that about 44% of the remaining errors in Czech are plausible variants or errors in the reference.

The systems in this study combine published techniques, cited where each is described. The project records do not show which papers informed each design choice. A citation therefore names the origin of a technique or the closest related work, and does not claim direct influence.

## 2. Methods

### 2.1 Task and metric

Given an unaccented string, the system returns a string with the same number of whitespace-delimited tokens. Strict token accuracy is the share of tokens that match the reference exactly, ignoring case. No sentence was skipped in any evaluation.

### 2.2 Evaluation sets

| Suite | Source and split | Sentences | Tokens | Role |
| :--- | :--- | ---: | ---: | :--- |
| `dev` | `vndiacritics-holdout v1.1` (Wiki, Legal, OpenSubtitles; doc-level 2%) | 3,000 | 55,399 | Development check (pure-Python era) |
| `test` | `vndiacritics-holdout v1.1` (doc-level 2%, disjoint from `dev`/train) | 3,000 | 54,661 | Held-out report only, never tuned |
| `external` | Tatoeba (`1,500`) + UD_Vietnamese-VTB (`1,500`) | 3,000 | 41,669 | Source-shift evaluation |
| `nrl` | `nrl-ai/vn-diacritic-eval` (`formal_72`, `business_55`, `conv_300`, `literary_800`) | 1,227 | 19,534 | Public benchmark |
| `ext-tune` | `external` minus 393 sentences overlapping `nrl` | 2,607 | 35,646 | **Sole tuning set** for Stage 1–3 & Option 6+/8a |

### 2.3 Training data and decontamination

**N-gram tables.** Documents are assigned to training, `dev` or `test` by a hash of the document identifier ([scripts/split_docs.py](../../scripts/split_docs.py)). Evaluation sentences that also occur in the training text are dropped from `dev`, `test` and `external`. The shipped tables are called `v2`. A larger research version, `v4`, is used with the neural models.

**Neural corpus.** [prep_lm_data.py](../../experiments/neural/prep_lm_data.py) builds 8,492,593 training sentences (236.8M tokens) and 10,000 validation sentences (278.8K tokens).

| Source | Sentences | Share |
|---|---:|---:|
| FineWeb-2 (`vie_Latn`; Penedo et al., 2025) | 3,600,000 | 42.3% |
| VOA Vietnamese | 1,980,817 | 23.3% |
| OpenSubtitles (Lison and Tiedemann, 2016) | 1,500,000 | 17.6% |
| Legal documents | 1,000,000 | 11.8% |
| Wikipedia | 421,776 | 5.0% |

All four evaluation sets were excluded by 9,828 exact sentence keys and 94,964 runs of eight words. This removed 433,138 sentences. A further 416,743 duplicates were removed; Lee et al. (2022) show why duplicates and overlap with evaluation data matter. The vocabulary has 32,768 entries, and 0.4075% of the alphabetic tokens in `ext-tune` are outside it.

### 2.4 Models

| Component | Description |
|---|---|
| `TaggerV2` | Bidirectional tagger, width 512, 8 layers, 43.50M parameters |
| `TaggerV2-Big` | Bidirectional tagger, width 768, 12 layers, partly trained (3 segments) |
| `L2R`, `R2L` | Causal language models over accented text, one for each direction |
| `lm_big` | Larger causal language model (210 MB) |
| N-gram tables | Bigram, trigram and case evidence, used for beam search |

**Architecture.** The models in the table are Transformers (Vaswani et al., 2017) with rotary position embeddings (Su et al., 2021), SwiGLU feed-forward layers (Shazeer, 2020) and RMSNorm (Zhang and Sennrich, 2019). They use no external pretrained weights and were trained with AdamW (Loshchilov and Hutter, 2019) and a cosine learning-rate schedule (Loshchilov and Hutter, 2017), without restarts. Several sentences share one training window, and the tagger's attention mask keeps them separate, as in Krell et al. (2021).

**Combination.** The tagger proposes accented forms. A beam search combines its scores with the n-gram scores. The language models then rescore the remaining hypotheses. Rescoring with models of both directions follows the same principle as in machine translation (Liu et al., 2016; Sennrich et al., 2016).

**Rescoring weights.** The final score is a weighted sum of model scores, which is a log-linear model (Och and Ney, 2002). The weights maximize the expected token accuracy over the hypotheses, an objective related to minimum risk training (Smith and Eisner, 2006) but without annealing. A coordinate search on the exact accuracy then refines them, similar in purpose to minimum error rate training (Och, 2003).

### 2.5 Parameter selection

Decoder settings and combination weights were selected on `ext-tune` only, with 5-fold cross-validation over sentences. For the neural systems, `dev`, `test` and `nrl` were graded after the settings were fixed.

## 3. Results

### 3.1 Accuracy

| System | Neural size | `dev` | `test` | `external` | `nrl` | `ext-tune` | Source |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| N-gram: `v2` bigram only (`K=10`) | 0 MB | 95.90%\* | 95.80%\* | 92.52%\* | 92.78%\* | 92.89%\* | `fill_matrix.py` (`v4` bi) |
| N-gram: `v2` trigram + case (shipped `v0.4.0`) | 0 MB | 97.55% | 97.44% | 94.39% | 93.96% | 94.83% | `bench/holdout_eval.py` |
| Stage 0: `v4` trigram + case (`K=10`) | 0 MB | 97.49% | 97.43% | 94.50% | 94.30% | 94.86% | `fill_matrix.py` |
| Stage 1: `v4 + big_final` + decode fixes | ~115 MB | 98.31% | 98.36% | 96.50% | 96.11% | 96.80% | `eval_v2.py` |
| Option 5: `TaggerV2` greedy | 83.0 MB | 98.28% | 98.41% | 96.99% | 96.52% | 97.25% | `fill_matrix.py` |
| Opt 6 orig: `TaggerV2 + v4` (`B=32`) | 83.0 MB | 98.52% | 98.63% | 97.20% | 96.90% | 97.42% | `opt6_expA.json` |
| Opt 6+ (Exp A): `T=1.8, lam=5, B=16, τ=5` | 83.0 MB | 98.54% | 98.65% | 97.21% | 96.95% | 97.42% | `opt6_expA.json` |
| Stage 2: 4 streams (`B=32`) | ~461 MB | 98.64% | 98.67% | 97.42% | 96.93% | 97.69% | `rescore.py` |
| Opt 8a-Compact: `W4A16 + bi_only, B=16, τ=5` | **69.8 MB** | 98.61% | 98.64% | 97.45% | **97.10%** | 97.65% | `phase2_results.json` |
| Opt 8a-Balanced: `W8A16 + bi_only, B=16, τ=5` | 130.2 MB | 98.63% | 98.68% | 97.52% | **97.07%** | 97.75% | `phase2_results.json` |
| Opt 8a-Fast: `fp16 + v4_full, B=8, τ=5` | 255.4 MB | 98.70% | **98.77%** | 97.55% | **97.14%** | 97.78% | `phase2_results.json` |
| Opt 8a orig: `fp16 + v4_full, B=16` | 251.0 MB | **98.72%** | 98.75% | 97.56% | **97.18%** | 97.77% | `fill_matrix.py` |
| Stage 3: 5 models (`B=64`) | 667.0 MB | 98.71% | 98.76% | **97.65%** | **97.16%** | **97.88%** | `rescore.py` |

*\*Measured with the `v4` bigram table and the trigram table disabled.*

### 3.2 Comparison with public models

The two `nrl-ai` models are fine-tuned from ViT5 (Phan et al., 2022) and BARTpho (Tran et al., 2021). The figures for other systems come from the `nrl-ai/vn-diacritic-vit5-base` model card, which reports word accuracy after Unicode and punctuation normalization. The figures for deRhodes and Stage 3 use strict token accuracy, so the comparison is approximate.

| System | Parameters | `formal_72` | `business_55` | `conv_300` | `literary_800` | Overall `nrl` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `nrl-ai/vn-diacritic-small` | 115 M | 91.51% | 94.44% | 90.68% | 86.33% | — |
| `Toshiiiii1/..._5th` | 200 M | 98.14% | 97.81% | 93.94% | 89.40% | — |
| `nrl-ai/vn-diacritic-vit5-base` | 220 M | 99.52% | 96.14% | 94.16% | 89.97% | — |
| deRhodes 0.4.0 (trigram, CPU) | 0 (tables) | 98.95% | 97.68% | 95.64% | 92.65% | 93.96% |
| **Stage 3 (5 models, `B=64`, T4)** | 350 M | **99.71%** | **98.84%** | **97.64%** | **96.58%** | **97.16%** |

### 3.3 Decoding corrections

Three defects explained many errors in the first combination of tagger and n-gram tables:

1. A limit of 10 candidates dropped 82 correct tokens, against 27 with a limit of 16. A pooled limit of 20 replaced it.
2. Forms that the tagger did not propose received a neutral score of 0.0. They now receive a penalty of -15.0.
3. Standalone punctuation, 12.5% of the tokens in `literary_800`, was encoded as a number and interrupted the search. It is now transparent to the tagger.

Together these corrections raised accuracy on `ext-tune` from 96.67% to 96.80% (1,186 to 1,140 errors), without training.

### 3.4 Contribution of each model

`TaggerV2` alone reaches 97.25% on `ext-tune`. The earlier tagger reaches 96.26% and the partly trained larger tagger 96.36%. Adding models one at a time gives these cross-validated results on `ext-tune` with a beam of 64:

| Models | Accuracy | Errors |
|---|---:|---:|
| Taggers and n-grams | 97.38% | 935 |
| + `L2R` | 97.69% | 823 |
| + `R2L` | 97.78% | 792 |
| + `lm_big` | 97.80% | 785 |

`lm_big` accounts for about 39% of the Stage 3 latency on a T4 GPU and adds 0.02 points. The compact systems therefore omit it.

### 3.5 Tagger and n-grams without a language model (Option 6+)

| Change | Result | Decision |
|---|---|---|
| Temperature (1.8) and search weight (5.0), beam 16 | `nrl` 96.90% to 96.95%, no added latency | Adopted |
| Trigram and case tables removed | `nrl` 96.81% | Rejected |
| Unigram index in a memory-mapped trie | Load 6.66 s to 11.6 ms; memory 1,095 MB to 35.6 MB; disk 47.6 MB to 23.4 MB | Adopted |
| Second refinement pass, without n-gram tables | `nrl` 96.60% (+0.08 points), `external` 97.00% | Adopted for this mode only |
| Second refinement pass, with n-gram tables | `nrl` 96.91% to 96.93% | Rejected |

The temperature divides the tagger's scores, as in temperature scaling (Guo et al., 2017). Here it was selected for accuracy on `ext-tune`, not for calibrated probabilities. The refinement pass keeps the most confident words and predicts the others again with those words visible. It resembles Mask-Predict (Ghazvininejad et al., 2019), but with a single extra pass.

### 3.6 Compact systems with language models (Option 8a)

- **Precision.** Native `fp16` weights and cross-entropy computed in chunks reduced peak GPU memory from 1,235.6 MB to 350.2 MB. Latency in batches of 64 fell from 24.40 to 16.10 ms per sentence.
- **Confidence gating.** Words with a clear tagger margin are fixed before the search. On 20% to 43% of sentences, this skips the beam search and the language models. Schwartz et al. (2020) apply the same idea, less computation for easy inputs, inside one model. With beam 16 and threshold 6.0, accuracy on `ext-tune` was 97.78%, against 97.77% without gating, at 7.03 ms per sentence. With beam 8 and threshold 5.0, latency was 3.74 ms.
- **Smaller n-gram tables.** Without the trigram and case tables, the system needs 174 MB less disk space and still reaches at least 97.07% on `nrl`. Without any n-gram table it reaches 96.99%.
- **Quantization.** 8-bit weights (130.2 MB) gave the same accuracy on `ext-tune`, 97.77%. 4-bit weights (69.8 MB) gave 97.75%. Both use plain rounding, by output channel for 8 bits and in groups of 128 weights for 4 bits. Methods that use calibration data, such as GPTQ (Frantar et al., 2023) and AWQ (Lin et al., 2024), were not tested.

## 4. Discussion

**The largest system is not clearly the best.** 8a-Fast reaches 98.77% on `test`, and the ungated 8a system 97.18% on `nrl`. Both omit the largest language model. These differences from Stage 3 are at most 0.02 points and are not meaningful.

**Wider context helps most where n-grams are weakest.** On `nrl`, the gain from the shipped decoder to `TaggerV2` is 2.56 points, and from `TaggerV2` to the full ensemble 0.64 points. On `test`, where the n-gram decoder is already strong, the total gain is 1.32 points.

**Compression costs little accuracy.** The 4-bit system is within 0.06 points of the full ensemble on `nrl` at about one tenth of its size.

**Narrative text and names remain difficult.** The Stage 3 ensemble makes 555 errors on `nrl`, and 474 of them (85.4%) are in `literary_800`. On `external` it makes 978 errors: 138 on Tatoeba and 840 on UD-VTB. Names that are also common words, such as `Thanh` and `thành`, are a frequent cause.

## 5. Threats to validity

- **`external` includes the tuning set.** `ext-tune` supplies 2,607 of its 3,000 sentences, so accuracy on `external` is probably optimistic for every tuned system.
- **`external` and `nrl` overlap.** They share 393 sentences (24 from Tatoeba, 369 from UD-VTB) and are not independent.
- **`nrl` was graded for many systems.** One rule in the shipped n-gram decoder was also chosen by comparing results on `nrl` ([review, section 4.5](2026-12-19-data-and-test-review.md)). Repeated use of one test set can make results optimistic (Recht et al., 2019), so small differences on this set should not be used to rank systems.
- **The neural results have no confidence intervals.** Several configurations differ by less than 0.1 points, which is 20 tokens on `nrl`. For the shipped decoder, the 95% interval on `nrl` is 0.9 points wide.
- **Latency comes from single machines.** Results on a Colab T4, a Colab CPU with 2 virtual cores and an Apple M3 are not comparable with each other. The CPU timing of the ONNX model uses 150 mostly conversational sentences.
- **External figures were not reproduced.** The results of other systems are quoted from a model card.

## 6. Data and model availability

The research corpus adds FineWeb-2, which requires attribution under ODC-By 1.0 and compliance with the Common Crawl terms of use. No corpus text and no model weights are distributed. [CORPORA.md](../../CORPORA.md) lists all sources and licenses, including one source of the shipped tables that has no stated license.

## 7. Reproducibility

| Item | Value or location |
| :--- | :--- |
| Locked Stage 3 weights (9) | `1.771,0.250,1.151,1.161,1.433,1.093,0.717,0.466,1.179` (`tv2, tv2_big, ng, l2r_t, l2r_c, r2l_t, r2l_c, big_t, big_c`) |
| Locked Option 8a weights (6) | `v4_full`: `1.198,0.916,1.263,1.768,0.856,1.144` · `v4_bi_only`: `1.651,0.141,1.547,1.696,1.212,0.876` |
| Neural checkpoints (`fp16`) | `.tmp/neural/lm/{tagger_v2,tv2_big,lm_l2r,lm_r2l,lm_big}_best.pt` (+ `.pt.json`) |
| Canonical JSON snapshots | `results/2026-12-21_opt6_opt8/{s1,s2,s3,s4,phase2,local_m3_opt6,opt6_expA,exp_opt6_mmap_m3,opt6_refine_eval,opt6_refine_frozen_eval}.json` |
| Detailed companion reports | [Option 8a Lite](2026-12-21-option8-lightweight-benchmark.md) · [Option 6+](2026-12-21-option6-plus-benchmark.md) · [Deployment & Efficiency](2026-12-22-deployment-and-efficiency-analysis.md) |

## References

- T. D. A. Dang and T. T. T. Nguyen (2020). [TDP – A hybrid diacritic restoration with Transformer decoder](https://aclanthology.org/2020.paclic-1.9/). *PACLIC*.
- E. Frantar, S. Ashkboos, T. Hoefler and D. Alistarh (2023). [GPTQ: Accurate post-training quantization for generative pre-trained transformers](https://arxiv.org/abs/2210.17323). *ICLR*.
- M. Ghazvininejad, O. Levy, Y. Liu and L. Zettlemoyer (2019). [Mask-Predict: Parallel decoding of conditional masked language models](https://aclanthology.org/D19-1633/). *EMNLP-IJCNLP*.
- C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger (2017). [On calibration of modern neural networks](https://arxiv.org/abs/1706.04599). *ICML*.
- M. M. Krell, M. Kosec, S. P. Perez and A. Fitzgibbon (2021). [Efficient sequence packing without cross-contamination](https://arxiv.org/abs/2107.02027). *arXiv*.
- K. Lee, D. Ippolito, A. Nystrom, C. Zhang, D. Eck, C. Callison-Burch and N. Carlini (2022). [Deduplicating training data makes language models better](https://aclanthology.org/2022.acl-long.577/). *ACL*.
- J. Lin et al. (2024). [AWQ: Activation-aware weight quantization for LLM compression and acceleration](https://arxiv.org/abs/2306.00978). *MLSys*.
- P. Lison and J. Tiedemann (2016). [OpenSubtitles2016: Extracting large parallel corpora from movie and TV subtitles](https://aclanthology.org/L16-1147/). *LREC*.
- L. Liu, M. Utiyama, A. Finch and E. Sumita (2016). [Agreement on target-bidirectional neural machine translation](https://aclanthology.org/N16-1046/). *NAACL-HLT*.
- I. Loshchilov and F. Hutter (2017). [SGDR: Stochastic gradient descent with warm restarts](https://arxiv.org/abs/1608.03983). *ICLR*.
- I. Loshchilov and F. Hutter (2019). [Decoupled weight decay regularization](https://arxiv.org/abs/1711.05101). *ICLR*.
- T. A. Luu and K. Yamamoto (2012). [A pointwise approach for Vietnamese diacritics restoration](https://doi.org/10.1109/IALP.2012.18). *IALP*.
- J. Náplava, M. Straka, P. Straňák and J. Hajič (2018). [Diacritics restoration using neural networks](https://aclanthology.org/L18-1247/). *LREC*.
- J. Náplava, M. Straka and J. Straková (2021). [Diacritics restoration using BERT with analysis on Czech language](https://arxiv.org/abs/2105.11408). *arXiv*.
- C. H. Nga, N. K. Thinh, P.-C. Chang and J.-C. Wang (2019). [Deep learning based Vietnamese diacritics restoration](https://doi.org/10.1109/ISM46123.2019.00074). *IEEE ISM*.
- M. T. Nguyen, Q. N. Nguyen and H. P. Nguyen (2012). [Vietnamese diacritics restoration as sequential tagging](https://doi.org/10.1109/rivf.2012.6169816). *IEEE RIVF*.
- F. J. Och (2003). [Minimum error rate training in statistical machine translation](https://aclanthology.org/P03-1021/). *ACL*.
- F. J. Och and H. Ney (2002). [Discriminative training and maximum entropy models for statistical machine translation](https://aclanthology.org/P02-1038/). *ACL*.
- G. Penedo et al. (2025). [FineWeb2: One pipeline to scale them all – Adapting pre-training data processing to every language](https://arxiv.org/abs/2506.20920). *arXiv*.
- T.-H. Pham, X.-K. Pham and P. Le-Hong (2017). [On the use of machine translation-based approaches for Vietnamese diacritic restoration](https://arxiv.org/abs/1709.07104). *IALP*.
- L. Phan, H. Tran, H. Nguyen and T. H. Trinh (2022). [ViT5: Pretrained text-to-text Transformer for Vietnamese language generation](https://aclanthology.org/2022.naacl-srw.18/). *NAACL Student Research Workshop*.
- B. Recht, R. Roelofs, L. Schmidt and V. Shankar (2019). [Do ImageNet classifiers generalize to ImageNet?](https://arxiv.org/abs/1902.10811). *ICML*.
- R. Schwartz, G. Stanovsky, S. Swayamdipta, J. Dodge and N. A. Smith (2020). [The right tool for the job: Matching model and instance complexities](https://aclanthology.org/2020.acl-main.593/). *ACL*.
- R. Sennrich, B. Haddow and A. Birch (2016). [Edinburgh neural machine translation systems for WMT 16](https://aclanthology.org/W16-2323/). *WMT*.
- N. Shazeer (2020). [GLU variants improve Transformer](https://arxiv.org/abs/2002.05202). *arXiv*.
- D. A. Smith and J. Eisner (2006). [Minimum risk annealing for training log-linear models](https://aclanthology.org/P06-2101/). *COLING/ACL*.
- J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen and Y. Liu (2021). [RoFormer: Enhanced Transformer with rotary position embedding](https://arxiv.org/abs/2104.09864). *arXiv*.
- N. L. Tran, D. M. Le and D. Q. Nguyen (2021). [BARTpho: Pre-trained sequence-to-sequence models for Vietnamese](https://arxiv.org/abs/2109.09701). *arXiv*.
- A. Vaswani et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). *NeurIPS*.
- B. Zhang and R. Sennrich (2019). [Root mean square layer normalization](https://arxiv.org/abs/1910.07467). *NeurIPS*.
