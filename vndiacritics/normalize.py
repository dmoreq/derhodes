"""Vietnamese text normalization: accent stripping and NFC folding."""

from __future__ import annotations

import unicodedata

_D_STROKE = str.maketrans({"đ": "d", "Đ": "D"})


def strip_accent(text: str) -> str:
    """Remove Vietnamese tone marks and đ/Đ, returning lowercase ASCII-ish text.

    Works for both NFC and NFD input. Đ/đ is handled explicitly because it is a
    distinct letter (U+0111), not a base letter plus a combining mark, so NFD will
    not decompose it.
    """
    return strip_accent_keep_case(text).lower()


def strip_accent_keep_case(text: str) -> str:
    """Same as `strip_accent` but preserves letter case.

    Use this when feeding a restorer: the restorer re-applies capitalization from
    the string it receives, so lowercasing first destroys that signal.
    """
    decomposed = unicodedata.normalize("NFD", text)
    without_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return without_marks.translate(_D_STROKE)


def nfc(text: str) -> str:
    """Return NFC-normalized text."""
    return unicodedata.normalize("NFC", text)


_TONES = frozenset("\u0300\u0301\u0303\u0309\u0323")  # huyền sắc ngã hỏi nặng
_VOWELS = frozenset("aeiouy")
# The only clusters whose tone position differs between the two conventions
# (old "hòa, khỏe, thủy" vs new "hoà, khoẻ, thuỷ"), and only in an open syllable:
# with a final consonant both conventions write "hoàng, khuyến".
_STYLE_CLUSTERS = frozenset({"oa", "oe", "uy"})


def _split_letters(word: str) -> list[list[str]]:
    """NFD-split a word into [base letter, non-tone marks, tone mark] entries."""
    letters: list[list[str]] = []
    for ch in unicodedata.normalize("NFD", word):
        if unicodedata.combining(ch) and letters:
            letters[-1][2 if ch in _TONES else 1] += ch
        else:
            letters.append([ch, "", ""])
    return letters


def _style_cluster_start(letters: list[list[str]]) -> int | None:
    """Index of an open oa/oe/uy cluster carrying its tone on the second vowel."""
    low = [b.lower() for b, _, _ in letters]
    start = next((i for i, b in enumerate(low) if b in _VOWELS), None)
    if start is None or start + 2 > len(low):
        return None
    end = start + 2
    if (
        "".join(low[start:end]) not in _STYLE_CLUSTERS
        or (start > 0 and low[start - 1] == "q")  # "qu": u is part of the onset
        or letters[start][1]  # ơ, â...: not this cluster
        or letters[start + 1][1]
        or (end < len(low) and low[end].isalpha())  # final consonant or 3-vowel cluster
        or not letters[start + 1][2]
    ):
        return None
    return start


def to_old_tone_style(word: str) -> str:
    """Rewrite new-style tone placement (hoà, thuỷ) to old style (hòa, thủy).

    The corpus mixes both conventions for the same word (ủy 1.31M vs uỷ 0.20M),
    which splits counts across two candidates and makes a correct new-style
    gold token score as an error. Old style is the corpus majority, so it is the
    canonical form. Only the oa/oe/uy open-syllable case is touched: any other
    misplaced mark ("qủa", "họat") is a typo, not a convention, and is left as is.
    Case and every non-tone mark are preserved.
    """
    letters = _split_letters(word)
    start = _style_cluster_start(letters)
    if start is None:
        return word
    letters[start][2], letters[start + 1][2] = letters[start + 1][2], ""
    return unicodedata.normalize("NFC", "".join(b + m + t for b, m, t in letters))
