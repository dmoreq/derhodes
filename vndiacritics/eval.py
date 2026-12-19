"""The one grader. Any report must come from here.

Deliberately counts sentences where the token count changed (`skipped`) instead of
silently dropping them, because silently dropping mismatches is what inflated the
reference project's published accuracy by about 4.8 points.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from itertools import pairwise

from vndiacritics.normalize import nfc, to_old_tone_style

# Spellings that are both standard, so a mismatch between them is not a
# restoration error. Pairs are keyed on the following word because the
# variant is only free in that collocation: "hàng ngày" == "hằng ngày", but
# "hàng hóa" is never "hằng hóa".
_VARIANT_WORDS = {"giầy": "giày"}
_VARIANT_PAIRS = {
    ("hàng", "ngày"): ("hằng", "ngày"),
    ("hàng", "năm"): ("hằng", "năm"),
    ("hàng", "tháng"): ("hằng", "tháng"),
    ("hàng", "tuần"): ("hằng", "tuần"),
    ("cám", "ơn"): ("cảm", "ơn"),
    ("hong", "kong"): ("hồng", "kông"),
}
_EDGE = re.compile(r"^(\W*)(.*?)(\W*)$", re.DOTALL)


@dataclass(frozen=True)
class Score:
    correct: int
    total: int
    skipped: int

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0


def canonical_tokens(tokens: list[str]) -> list[str]:
    """Lowercase, old-style tone placement, and one spelling per free variant.

    Punctuation around a token is kept, so a punctuation change still counts
    as a mismatch; only the word core is canonicalized.
    """
    parts = [list(_EDGE.match(to_old_tone_style(t.lower())).groups()) for t in tokens]
    for p in parts:
        p[1] = _VARIANT_WORDS.get(p[1], p[1])
    for a, b in pairwise(parts):
        a[1], b[1] = _VARIANT_PAIRS.get((a[1], b[1]), (a[1], b[1]))
    return ["".join(p) for p in parts]


def score(
    gold: list[str], pred: list[str], case_sensitive: bool = False, normalize: bool = False
) -> Score:
    """Token-level accuracy. Case-insensitive by default (the diacritic task).

    case_sensitive=True grades letter case too -- the truecaser's grader.
    normalize=True grades through canonical_tokens(): tone-placement style and
    free spelling variants are not errors. It folds case, so it cannot be
    combined with case_sensitive. Report it next to the strict number, never
    instead of it.
    """
    if normalize and case_sensitive:
        raise ValueError("normalize=True folds case; it cannot grade case")
    correct = total = skipped = 0
    for g, p in zip(gold, pred):
        gw, pw = g.split(), p.split()
        if normalize:
            gw, pw = canonical_tokens(gw), canonical_tokens(pw)
        if len(gw) != len(pw):
            skipped += 1
            continue
        for a, b in zip(gw, pw):
            total += 1
            correct += (a == b) if case_sensitive else (a.lower() == b.lower())
    skipped += abs(len(gold) - len(pred))
    return Score(correct=correct, total=total, skipped=skipped)


def split_sentences(text: str) -> list[str]:
    """Split into sentences the same way the reference implementation did.

    Whitespace/punctuation normalisation happens BEFORE splitting, so that a stray
    " : " between words is collapsed rather than becoming its own token. Getting this
    order wrong shifts the token count (9020 vs 8995 on the reference corpus) and
    makes accuracy numbers incomparable.
    """
    norm = re.sub(r"[\t\"':\(\)]", " ", text)
    norm = re.sub(r"\s{2,}", " ", norm)
    return [s.strip() for s in re.split(r"[\.\!\n\;\?]", norm) if s.strip()]


def read_gold(text: str) -> list[str]:
    """Gold sentences of a gold file: drop `#` comment lines, split, NFC.

    The project's gold files carry `#` headers and `# === register: X ===`
    markers. Splitting the raw text graded them as sentences: 106 of the 883
    "out-of-domain" tokens were the English license header.
    """
    body = "\n".join(ln for ln in text.split("\n") if not ln.lstrip().startswith("#"))
    return [nfc(s) for s in split_sentences(body)]


def read_registers(text: str) -> dict[str, list[str]]:
    """Gold lines of a `# === register: X ===` file, per register, NFC, one per line."""
    out: dict[str, list[str]] = {}
    current = "none"
    for line in text.split("\n"):
        s = line.strip()
        if s.startswith("# === register:"):
            current = s.removeprefix("# === register:").strip(" =")
        elif s and not s.startswith("#"):
            out.setdefault(current, []).append(nfc(s))
    return out


def bootstrap_ci(
    per_sentence: list[tuple[int, int]], reps: int = 2000, seed: int = 1
) -> tuple[float, float]:
    """95% interval of token accuracy, resampling SENTENCES (errors cluster by
    sentence, so a token-level binomial interval is too narrow)."""
    rng = random.Random(seed)  # nosec B311: seeded resampling for statistics, not security
    n = len(per_sentence)
    stats = []
    for _ in range(reps):
        c = t = 0
        for _ in range(n):
            a, b = per_sentence[rng.randrange(n)]
            c += a
            t += b
        stats.append(c / t if t else 0.0)
    stats.sort()
    return stats[int(0.025 * reps)], stats[int(0.975 * reps) - 1]
