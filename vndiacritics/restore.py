"""Bigram Viterbi diacritic restoration, with an optional second-order (trigram) decoder.

Design notes that must not be "cleaned up":

1. The UNK penalty is applied whenever either the bigram count or the previous
   word's unigram count is zero. It is a strong negative constant. Removing this
   branch costs about 19 accuracy points (measured); scaling it by unk_scale=0.7
   gains 0.2 (Model.load default with the trigram table). When the PREVIOUS word is
   unknown (a number, a foreign word, a punctuation-only token) the chain
   restarts: UNK plus the current word's unigram log-probability, so "Điều 7
   của" no longer picks "cùa" on a 23-count bigram.
2. The unigram prior is added ONLY on the second column (i == 1) and uses the
   PREVIOUS word's count. This mirrors the reference implementation; changing it
   to i == 2, or to the current word, moves accuracy by several points.
3. Punctuation is stripped from token edges before lookup and re-attached after.
   Corpus keys are bare syllables, so looking up "đồng." silently fails and the
   token passes through unaccented. This is the single biggest correctness trap.
4. Case is restored per character positionally against the original input, because
   accent insertion does not change string length for these corpora.
"""

from __future__ import annotations

import heapq
import math
import re
from collections.abc import Callable
from typing import Protocol

from vndiacritics.index import CandidateIndex
from vndiacritics.truecase import Truecaser

_MIN = float("-inf")
# A token after one of these starts a sentence: its capital says nothing.
_SENTENCE_END = (".", "?", "!", "…", ":")


class Counter(Protocol):
    """Anything that can answer `count of key`, returning `default` when absent."""

    def get(self, key: str, default: int = 0) -> int: ...


class Restorer:
    def __init__(
        self,
        unigram: dict[str, int],
        index: CandidateIndex,
        bigram: Counter,
        bigram_size: int | None = None,
        bigram_total: int | None = None,
        max_candidates: int | None = 10,
        bigram_skip_below: int | None = None,
        bigram_conf_k: int | None = None,
        truecaser_factory: Callable[[], Truecaser] | None = None,
        trigram: Counter | None = None,
        trigram_k: int = 1000,
        state_beam: int = 20,
        case_evidence: Counter | None = None,
        case_weight: float = 1.0,
        case_bigram_weight: float = 1.0,
        unk_scale: float = 1.0,
        trigram_weight: float = 1.0,
        trigram_hit_bonus: float = 0.0,
    ) -> None:
        self._uni = unigram
        self._idx = index
        self._bi = bigram
        # Beam width. Re-measured on the register-balanced corpus (2026-12-19):
        # K=8 dropped the gold form for 28 of 485 errors (e.g. "dở dang" ->
        # "do đảng": "dở" is the 9th most frequent form of "do"). K=10 recovers
        # +21 in-domain / +2 out-of-domain tokens for ~17% throughput; K=16 and
        # unbounded gain at most 9 more in-domain tokens and LOSE out-of-domain
        # ones, at 35-40% throughput. On the 2017 corpus K=8 was the knee.
        if max_candidates is not None and max_candidates <= 0:
            raise ValueError("max_candidates must be positive")
        self._max_candidates = max_candidates
        # Skip the bigram lookup when the right-hand candidate's unigram count is
        # below this. A skipped pair scores UNK, which is exactly what a genuine
        # miss scores, so the only possible harm is losing a real hit that would
        # have flipped the argmax. Measured on the reference corpus: 33% of trie
        # walks avoided, 1 flipped column in 8,993 (0.011%), 0.01 accuracy points.
        #
        # Default scales with table size instead of being an absolute count. An
        # absolute default of 20 silently broke small vocabularies: with a toy
        # table where a real word had count 10, it was skipped and the wrong form
        # won. 1e-4 * total puts the cut far below any word a real corpus values.
        # 0 disables the skip entirely.
        self._v1 = len(unigram)
        self._t1 = sum(unigram.values())
        if bigram_skip_below is None:
            # Scale with vocabulary size, not total token count: a count of 20 is
            # negligible in a 216k-word corpus but may be a common word in a toy
            # table. 1e-4 * |V| gives 21 here and 0 for small tables.
            bigram_skip_below = int(self._v1 * 1e-4)
        self._bigram_skip_below = bigram_skip_below
        size = bigram_size if bigram_size is not None else getattr(bigram, "size", None)
        total = bigram_total if bigram_total is not None else getattr(bigram, "total", None)
        if size is None:
            size = len(bigram)  # type: ignore[arg-type]
        if total is None:
            total = sum(bigram.values())  # type: ignore[attr-defined]
        # unk_scale < 1 softens the penalty for an unseen pair. Measured with the
        # trigram decoder (2026-12-19, external minus the 393 nrl-ai sentences): 0.7 best,
        # 0.6-0.8 all gain, 0.5 collapses (-0.57). 1.0 is the reference value.
        if unk_scale <= 0:
            raise ValueError("unk_scale must be positive")
        self._unk = unk_scale * math.log(1.0 / (2 * (size + total + 1)))
        # Jelinek-Mercer confidence for the bigram score. The raw ratio
        # log((n2+1)/(n1+1)) lets a pair observed twice over a tiny denominator
        # (2/53) outrank a massive one (71,291/2.9M): the ratio carries no sense
        # of how much the denominator can be trusted. bigram_conf_k blends the
        # bigram ratio toward the current word's unigram probability with
        # lambda = n1/(n1+K), so evidence from a thin context shrinks toward the
        # unigram prior. Measured sweep on the reference corpus
        # (bench/ab_confidence.py): K=1000 is best on BOTH golds (in-domain
        # 96.05% vs 96.01% legacy, out-domain 95.58% vs 95.24%) and fixes the
        # number-context bug; K=10000 regresses in-domain.
        #
        # Default scales with corpus mass, same lesson as bigram_skip_below: an
        # absolute K=1000 is 2.5e-6 of the reference corpus (400.5M tokens) but
        # 41% of a toy table, where it drowns real bigram evidence. Auto mode
        # keeps the measured K on the reference corpus and ~0 (legacy scoring)
        # on small tables. Pass 0 to disable, or an explicit int to force one.
        # Re-measure K after any corpus change (see WS2 in
        # docs/reports/2026-10-25-number-context-fix.md).
        if bigram_conf_k is None:
            bigram_conf_k = int(self._t1 * 1000 / 1_131_088_716)
        self._conf_k = bigram_conf_k
        self._uni_denom = self._t1 + self._v1
        # Optional statistical truecaser (corpus v2). None keeps the default
        # case="preserve" contract; case="correct" without one raises. The
        # factory runs on the FIRST case="correct" call and the result is
        # cached: building the case tables costs seconds and gigabytes, and
        # default-mode users never pay it.
        self._truecaser_factory = truecaser_factory
        self._truecaser: Truecaser | None = None
        # Optional pruned trigram table (scripts/build_trigrams.py): 3-word keys
        # hold trigram counts, 2-word keys the matching context counts. None
        # keeps the bigram decoder, unchanged. trigram_k blends toward the
        # bigram probability exactly as bigram_conf_k blends toward the
        # unigram one; state_beam bounds the second-order states kept per
        # column. See _viterbi2.
        if state_beam <= 0:
            raise ValueError("state_beam must be positive")
        self._tri = trigram
        self._tri_k = trigram_k
        # Log-linear weight of the blended trigram against the bigram score:
        # w * log p3 + (1 - w) * log p2. 1.0 is the plain blend; 0.8 measured best
        # together with unk_scale=0.7 (0.6-0.9 all within 0.05).
        self._tri_w = trigram_weight
        # Flat bonus when the exact trigram is attested (n3 > 0): the blend alone
        # lets a well-attested bigram path outweigh a seen trigram. 0.5 measured
        # on clean ext-tune: +0.09 (0.3-2.0 all within 0.02). 0 disables it.
        self._tri_hit = trigram_hit_bonus
        self._state_beam = state_beam
        # Optional case evidence (truecase.build_case_store): a capital in the
        # middle of a sentence is a signal the lowercase tables throw away.
        # For such a token every candidate form f earns
        #   case_weight * log((title_mid(f)+1) / (lower(f)+title_mid(f)+2))
        #   + case_bigram_weight * log(cased_bigram(prev, Title(f)) + 1),
        # so "Chương" after "Ông" keeps the name instead of "chưởng". Used by
        # the trigram decoder only, from the third column on: that is the
        # measured configuration (2026-12-19, external minus the 393 nrl-ai sentences:
        # +0.30 on top of the restart prior; the lowercase-token variant cost
        # 0.5 on dev and is not used).
        self._case = case_evidence
        self._case_w = case_weight
        self._case_bw = case_bigram_weight

    @staticmethod
    def _split_punct(token: str) -> tuple[str, str, str]:
        """Split a token into (leading punctuation, core, trailing punctuation)."""
        i, j = 0, len(token)
        while i < j and not token[i].isalnum():
            i += 1
        while j > i and not token[j - 1].isalnum():
            j -= 1
        return token[:i], token[i:j], token[j:]

    def _columns(self, tokens: list[str]) -> tuple[list[list[str]], list[tuple[str, str]]]:
        cols: list[list[str]] = []
        affixes: list[tuple[str, str]] = []
        k = self._max_candidates
        uni_get = self._uni.get
        for t in tokens:
            lead, core, trail = self._split_punct(t)
            if core:
                forms = self._idx.candidates(core.lower())
                if not forms:
                    forms = [core.lower()]
                elif k is not None and len(forms) > k:
                    # Keep the highest-unigram forms: the DP can almost never
                    # recover a form whose unigram count is far below the rest.
                    forms = sorted(forms, key=lambda w: -uni_get(w, 0))[:k]
            else:
                # Punctuation-only token: _split_punct returned (t, "", ""), so an
                # empty core plus the whole token as leading affix rebuilds it exactly
                # once. Using [t] here duplicated the token.
                forms = [""]
            cols.append(forms)
            affixes.append((lead, trail))
        return cols, affixes

    def restore(self, text: str, case: str = "preserve") -> str:
        """Restore diacritics without disturbing the input's whitespace layout.

        Whitespace between tokens is copied verbatim from the source rather than
        rejoined with single spaces, and case is reapplied per token. Doing it on the
        whole joined string previously shifted every character after the first extra
        space, which corrupted case in the rest of the sentence.

        case="preserve" (default) keeps the input's letter case positionally --
        the long-standing contract. case="correct" hands the chosen words to the
        truecaser (vndiacritics/truecase.py), which decides case from corpus
        statistics; requires a corpus directory with case.tsv (corpus v2).
        """
        if case not in ("preserve", "correct"):
            raise ValueError(f"case must be 'preserve' or 'correct', got {case!r}")
        if not text.strip():
            return text
        matches = list(re.finditer(r"\S+", text))
        tokens = [m.group() for m in matches]
        cols, affixes = self._columns(tokens)
        if len(cols) == 1:
            chosen = [max(cols[0], key=lambda w: self._uni.get(w, 0))]
        elif self._tri is not None and len(cols) > 2:
            chosen = self._viterbi2(cols, self._case_bonuses(tokens, cols))
        else:
            chosen = self._viterbi(cols)
        if case == "correct":
            decided = self._resolve_truecaser().correct(tokens, chosen)
        else:
            decided = [None] * len(chosen)
        out: list[str] = []
        end = 0
        for m, word, dec, (lead, trail) in zip(matches, chosen, decided, affixes):
            out.append(text[end : m.start()])
            if dec is None:
                out.append(self._reapply_case(m.group(), lead + word + trail))
            else:
                out.append(lead + dec + trail)
            end = m.end()
        out.append(text[end:])
        return "".join(out)

    def _resolve_truecaser(self) -> Truecaser:
        """Return the truecaser, building it on first use; raise without stats."""
        if self._truecaser is None:
            if self._truecaser_factory is None:
                raise ValueError(
                    "case='correct' requires case statistics; this corpus has none "
                    "(run scripts/fetch_corpus.sh to build it)"
                )
            self._truecaser = self._truecaser_factory()
        return self._truecaser

    def _transition_score(self, n1: int, n2: int, kp_uni: float) -> float:
        """Score one (prev, cur) pair from bigram evidence. Load-bearing arithmetic.

        conf_k > 0: Jelinek-Mercer pseudo-count form p = (n2 + K*p_uni)/(n1 + K).
        conf_k = 0: the reference formula log((n2+1)/(n1+1)), unchanged. Zero
        bigram evidence scores UNK either way. See the __init__ note.
        """
        if n1 > 0 and n2 > 0:
            if self._conf_k > 0:
                return math.log((n2 + kp_uni) / (n1 + self._conf_k))
            return math.log((n2 + 1) / (n1 + 1))
        if n1 == 0 and self._conf_k > 0:
            # Unknown predecessor: restart the chain on the unigram prior
            # (kp_uni / K == p_uni(cur)). Plain UNK made every candidate tie
            # on the prior, so a rare bigram after it decided alone. Measured
            # 2026-12-19: external +0.12, nrl-ai +0.65 (UD-VTB splits
            # punctuation into its own tokens), dev +0.18.
            return self._unk + math.log(kp_uni / self._conf_k)
        return self._unk

    def _best_transition(
        self,
        prev_col: list[str],
        prev_score: list[float],
        cur: str,
        add_prior: bool,
    ) -> tuple[float, int]:
        """Score `cur` against every predecessor; return (best score, argmax index).

        Extracted from `_viterbi` only to bound cognitive complexity. The scoring
        arithmetic (skip rule, UNK fallback, prior on the second column) is the
        load-bearing logic documented in the module docstring -- keep it identical.
        """
        uni_get = self._uni.get
        bi_get = self._bi.get
        skip_below = self._bigram_skip_below
        conf_k = self._conf_k
        uni_denom = self._uni_denom
        # K * p_uni(cur) is a per-COLUMN constant: hoisted here it turns the
        # Jelinek-Mercer blend into one add + one div + one log per pair --
        # the same op count as the legacy formula, so the fix costs no
        # throughput. p = (n2 + K*p_uni) / (n1 + K) == lam*(n2/n1) + (1-lam)*p_uni.
        kp_uni = conf_k * (uni_get(cur, 0) + 1) / uni_denom if conf_k > 0 else 0.0
        best = _MIN
        arg = 0
        cur_ok = skip_below <= 0 or uni_get(cur, 0) >= skip_below
        for k, prev in enumerate(prev_col):
            n1 = uni_get(prev, 0)
            if cur_ok and n1 >= skip_below:
                n2 = bi_get(prev + " " + cur, 0)
            else:
                n2 = 0
            s = prev_score[k] + self._transition_score(n1, n2, kp_uni)
            if add_prior:
                s += math.log((n1 + 1) / uni_denom)
            if s > best:
                best = s
                arg = k
        return best, arg

    def _viterbi(self, cols: list[list[str]]) -> list[str]:
        score = [[_MIN] * len(c) for c in cols]
        back = [[0] * len(c) for c in cols]
        for j in range(len(cols[0])):
            score[0][j] = 0.0
        for i in range(1, len(cols)):
            add_prior = i == 1
            for j, cur in enumerate(cols[i]):
                score[i][j], back[i][j] = self._best_transition(
                    cols[i - 1], score[i - 1], cur, add_prior
                )
        idx = max(range(len(cols[-1])), key=lambda j: score[-1][j])
        out: list[str] = [""] * len(cols)
        out[-1] = cols[-1][idx]
        for i in range(len(cols) - 2, -1, -1):
            idx = back[i + 1][idx]
            out[i] = cols[i][idx]
        return out

    def _transition_row(self, prev_col: list[str], cur: str, add_prior: bool) -> list[float]:
        """Every predecessor's transition score into `cur`, without the max.

        Same arithmetic as _best_transition (skip rule, UNK, prior on the
        second column), which stays separate because the bigram decoder's
        speed depends on not building this list. A test pins them equal.
        """
        uni_get = self._uni.get
        bi_get = self._bi.get
        skip_below = self._bigram_skip_below
        uni_denom = self._uni_denom
        n_cur = uni_get(cur, 0)
        kp_uni = self._conf_k * (n_cur + 1) / uni_denom if self._conf_k > 0 else 0.0
        cur_ok = skip_below <= 0 or n_cur >= skip_below
        row = []
        for prev in prev_col:
            n1 = uni_get(prev, 0)
            n2 = bi_get(prev + " " + cur, 0) if cur_ok and n1 >= skip_below else 0
            s = self._transition_score(n1, n2, kp_uni)
            if add_prior:
                s += math.log((n1 + 1) / uni_denom)
            row.append(s)
        return row

    def _case_bonuses(
        self, tokens: list[str], cols: list[list[str]]
    ) -> list[list[list[float]] | None]:
        """Per column, the case-evidence bonus [cur m][prev j], or None.

        Only a title-case token inside a sentence carries evidence; ALL-CAPS
        and sentence-initial capitals say nothing about the word. See __init__.
        """
        out: list[list[list[float]] | None] = [None] * len(cols)
        if self._case is None:
            return out
        cores = [self._split_punct(t)[1] for t in tokens]
        # From column 2: column 1 too was measured, +9/-4 errors, i.e. noise.
        for i in range(2, len(cols)):
            c = cores[i]
            if not c[:1].isupper() or (len(c) > 1 and c.isupper()):
                continue
            if tokens[i - 1].endswith(_SENTENCE_END):
                continue
            out[i] = self._case_rows(cores[i - 1], cols[i - 1], cols[i])
        return out

    def _case_rows(
        self, prev_core: str, prev_col: list[str], cur_col: list[str]
    ) -> list[list[float]]:
        get = self._case.get
        # The cased bigram is keyed as observed, so the predecessor takes the
        # input's own case ("Ông", "ÔNG"), the current word title case.
        prevs = [self._reapply_case(prev_core, p) + " " for p in prev_col]
        rows = []
        for f in cur_col:
            title = f[:1].upper() + f[1:]
            cap = get(title, 0)
            e = self._case_w * math.log((cap + 1) / (get(f, 0) + cap + 2))
            if self._case_bw:
                rows.append([e + self._case_bw * math.log(get(p + title, 0) + 1) for p in prevs])
            else:
                rows.append([e] * len(prevs))
        return rows

    def _blend(self, p2: float, trigram: str, n_ctx: int) -> float:
        """Trigram score of one attested context: JM blend, log-linear weight, hit bonus."""
        n3 = self._tri.get(trigram, 0)
        tk = self._tri_k
        p3 = math.log((n3 + tk * math.exp(p2)) / (n_ctx + tk))
        score = self._tri_w * p3 + (1.0 - self._tri_w) * p2
        return score + self._tri_hit if n3 else score

    def _extend(
        self,
        states: dict[tuple[int, int], tuple[float, int]],
        cols: list[list[str]],
        i: int,
        case_bonus: list[list[float]] | None = None,
    ) -> dict[tuple[int, int], tuple[float, int]]:
        """One second-order step: states (k, j) over columns (i-2, i-1) -> (j, m).

        Trigram score is Jelinek-Mercer toward the bigram probability:
        p = (n3 + K * p2) / (n_ctx + K). A context the table does not hold
        (n_ctx == 0), or an UNK bigram, scores the plain bigram, so the decoder
        degrades to the first-order one where trigram evidence is absent.
        """
        tri_get = self._tri.get
        unk = self._unk
        cur_col = cols[i]
        bigram = [self._transition_row(cols[i - 1], c, False) for c in cur_col]
        top = heapq.nlargest(self._state_beam, states.items(), key=lambda kv: kv[1][0])
        new: dict[tuple[int, int], tuple[float, int]] = {}
        for (k, j), (s, _) in top:
            ctx = cols[i - 2][k] + " " + cols[i - 1][j]
            n_ctx = tri_get(ctx, 0)
            for m, c in enumerate(cur_col):
                p2 = bigram[m][j]
                # An unseen bigram (scored UNK: a number, a foreign word, a rare
                # pair) has no trigram either, since count(a b c) <= count(b c).
                # Blending it anyway would only shrink it by the context's mass,
                # so a frequent context ("trong năm") loses to a rare one
                # ("trồng nấm") in front of every number. Keep the bigram score.
                if n_ctx and p2 != unk:
                    p2 = self._blend(p2, ctx + " " + c, n_ctx)
                v = s + p2
                if case_bonus is not None:
                    v += case_bonus[m][j]
                old = new.get((j, m))
                if old is None or v > old[0]:
                    new[(j, m)] = (v, k)
        return new

    def _viterbi2(
        self, cols: list[list[str]], case_bonus: list[list[list[float]] | None] | None = None
    ) -> list[str]:
        """Second-order Viterbi over (previous, current) states, beam-pruned."""
        if case_bonus is None:
            case_bonus = [None] * len(cols)
        first = [self._transition_row(cols[0], c, True) for c in cols[1]]
        states = {
            (k, j): (first[j][k], -1) for j in range(len(cols[1])) for k in range(len(cols[0]))
        }
        history = [states]
        for i in range(2, len(cols)):
            states = self._extend(states, cols, i, case_bonus[i])
            history.append(states)
        k, j = max(states, key=lambda kj: states[kj][0])
        idx = [0] * len(cols)
        idx[-2], idx[-1] = k, j
        for i in range(len(cols) - 1, 1, -1):
            back = history[i - 1][(idx[i - 1], idx[i])][1]
            idx[i - 2] = back
        return [col[x] for col, x in zip(cols, idx)]

    @staticmethod
    def _reapply_case(original: str, restored: str) -> str:
        n = min(len(original), len(restored))
        chars = [restored[i].upper() if original[i].isupper() else restored[i] for i in range(n)]
        return "".join(chars) + restored[n:]
