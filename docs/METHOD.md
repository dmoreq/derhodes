# Method

This document specifies the decoder shipped in deRhodes 0.4.0. The implementation is in [`derhodes/restore.py`](../derhodes/restore.py), and [EVALUATION.md](EVALUATION.md) reports its accuracy.

## 1. Problem

The input is a sequence of whitespace-delimited tokens $x_1, \dots, x_n$ without diacritics. The task is to find the accented sequence $y_1, \dots, y_n$ that a Vietnamese writer would have used. Removing the marks from $y_i$ must give $x_i$, so each token has a finite set of candidates and the output has the same number of tokens as the input.

The difficulty is lexical ambiguity. For example, `ban` can stand for `bạn` (friend), `bán` (sell), `bàn` (table) or `ban` (committee), and only the context decides.

## 2. Pipeline

```mermaid
flowchart LR
    A["Input text"] --> B["Tokenize and split edge punctuation"]
    B --> C["Look up candidates"]
    C --> D["Second-order Viterbi search"]
    D --> E["Restore case and layout"]
    E --> F["Output text"]
```

## 3. Candidate generation

An index maps each unaccented syllable to every accented form in the unigram table ([`derhodes/index.py`](../derhodes/index.py)).

- Punctuation is removed from token edges before the lookup and attached again afterwards.
- The 10 forms with the highest unigram counts are kept.
- A token without candidates, such as a number or a foreign word, passes through unchanged.

The lookup removes any marks in the input first. The decoder therefore decides every token again, including tokens that already had correct marks.

## 4. Scoring

Notation: $n(\cdot)$ is a corpus count, $N$ the number of unigram tokens, and $V$ the number of unigram types.

### 4.1 Bigram score

The unigram probability uses add-one smoothing:

```math
p_1(w) = \frac{n(w) + 1}{N + V}
```

The bigram score interpolates toward it with a pseudo-count $K_2$:

```math
s_2(v, w) = \log \frac{n(v, w) + K_2 \, p_1(w)}{n(v) + K_2}
```

This is linear interpolation (Jelinek and Mercer, 1980) with a weight of $n(v) / (n(v) + K_2)$ on the bigram estimate. The count-dependent weight has the form of a Dirichlet prior (MacKay and Bauman Peto, 1995). Chen and Goodman (1996) compare interpolation with other smoothing methods. It prevents a pair seen twice after a rare word from outranking a pair seen thousands of times after a common word.

Two cases use a penalty $U$ instead:

```math
U = \alpha \log \frac{1}{2\,(B + N_B + 1)}
```

Here $B$ is the number of bigram types, $N_B$ the number of bigram tokens, and $\alpha$ a scale factor.

| Case | Score |
|---|---|
| The pair is unseen, $n(v, w) = 0$ | $U$ |
| The previous word is unknown, $n(v) = 0$ | $U + \log p_1(w)$ |

The second case restarts the chain after a number or a foreign word. It has the form of "stupid backoff" (Brants et al., 2007): a fixed penalty plus the unigram score.

A pair is treated as unseen, without a table lookup, when either word has a count below $10^{-4} V$. The first transition also adds $\log p_1(v)$ for the first word.

### 4.2 Trigram score

When the context $(u, v)$ is in the trigram table and the bigram $(v, w)$ was seen, the bigram score is extended:

```math
p_3 = \frac{n(u, v, w) + K_3 \, e^{s_2(v, w)}}{c(u, v) + K_3}
```

```math
s_3(u, v, w) = \lambda \log p_3 + (1 - \lambda)\, s_2(v, w) + \beta \, [\, n(u, v, w) > 0 \,]
```

$c(u, v)$ counts how often the context is followed by another token. In all other cases $s_3 = s_2$, so the decoder falls back to the bigram model.

### 4.3 Case evidence

A capital letter inside a sentence suggests a proper name. For a title-case token that does not start a sentence, each candidate $w$ after $v$ receives a bonus:

```math
b(v, w) = \log \frac{t(w) + 1}{l(w) + t(w) + 2} + \log\bigl(n_c(v, W) + 1\bigr)
```

$t(w)$ counts title-case occurrences inside sentences, $l(w)$ lowercase occurrences, and $n_c(v, W)$ occurrences of the cased pair with $W$ in title case. The bonus applies from the third token on. Tokens written entirely in capitals receive no bonus.

## 5. Search

The decoder runs a second-order Viterbi search (Viterbi, 1967). A state is a pair (previous form, current form), and the 20 best states per position are extended. An analysis of the wrong sentences in the tuning set found no error caused by this beam ([review, section 4.6](reports/2026-12-19-data-and-test-review.md)).

- Two-token inputs use the first-order search.
- One-token inputs return the most frequent form.
- The search treats its input as one sequence. The API does not split sentences, and the command line decodes one line at a time.

If `tri.trie` is missing, the decoder uses the bigram score only.

## 6. Case restoration

By default, the case of each input letter is copied to the output. With `case="correct"`, a statistical truecaser ([`derhodes/truecase.py`](../derhodes/truecase.py)) decides the case of each restored word from:

- lowercase, title-case and all-capitals counts for the word,
- its position in the sentence,
- counts of capitalized pairs such as `Hà Nội`,
- lists of person and place names.

A word without case statistics keeps the case of the input. The design follows Lita et al. (2003).

## 7. Tables

| File | Content | Size |
|---|---|---:|
| `uni.tsv` | Unigram counts | 47.0 MB |
| `bi.trie` | Bigram counts, minimum count 2 | 44.2 MB |
| `tri.trie` | Trigram and context counts, minimum count 2 | 114.8 MB |
| `case.trie` | Case evidence for the decoder | 32.1 MB |
| `case.tsv`, `case_bi.tsv` | Truecaser statistics, loaded on first use | 108.8 MB |

Before the counts are merged, every key is rewritten to one tone-placement convention (`hoà` becomes `hòa`), so that two spellings of a word do not split its count. [CORPORA.md](../CORPORA.md) lists the sources.

## 8. Parameters

| Symbol | Setting | Value |
|---|---|---:|
| | `max_candidates` | 10 |
| | `state_beam` | 20 |
| $K_2$ | `bigram_conf_k` | 1000 |
| $K_3$ | `trigram_k` | 1000 |
| $\alpha$ | `unk_scale` | 0.7 |
| $\lambda$ | `trigram_weight` | 0.8 |
| $\beta$ | `trigram_hit_bonus` | 0.5 |

`model.json` in the corpus directory stores the last five values. They were measured on this corpus and must be measured again if the corpus changes. [EVALUATION.md](EVALUATION.md#5-ablation) shows the effect of each component.

## References

- T. Brants, A. C. Popat, P. Xu, F. J. Och and J. Dean (2007). [Large language models in machine translation](https://aclanthology.org/D07-1090/). *EMNLP-CoNLL*.
- S. F. Chen and J. Goodman (1996). [An empirical study of smoothing techniques for language modeling](https://aclanthology.org/P96-1041/). *ACL*.
- F. Jelinek and R. L. Mercer (1980). Interpolated estimation of Markov source parameters from sparse data. *Workshop on Pattern Recognition in Practice*.
- L. V. Lita, A. Ittycheriah, S. Roukos and N. Kambhatla (2003). [tRuEcasIng](https://aclanthology.org/P03-1020/). *ACL*.
- D. J. C. MacKay and L. C. Bauman Peto (1995). [A hierarchical Dirichlet language model](https://doi.org/10.1017/S1351324900000218). *Natural Language Engineering*.
- A. J. Viterbi (1967). [Error bounds for convolutional codes and an asymptotically optimum decoding algorithm](https://doi.org/10.1109/TIT.1967.1054010). *IEEE Transactions on Information Theory*.
