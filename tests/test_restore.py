import pytest

from derhodes.index import CandidateIndex
from derhodes.restore import Restorer


def make_restorer(uni, bi):
    return Restorer(uni, CandidateIndex(uni), bi)


def test_single_word_picks_most_common():
    r = make_restorer({"con": 10, "còn": 99}, {})
    assert r.restore("con") == "còn"


def test_confidence_blend_prefers_massive_denominator():
    """The number-context fix in miniature (docs/reports/archive/2026-10-25-number-context-fix.md).

    Structure mirrors the real bug: 'trong'/'tróng' both score UNK after the
    severed column, so the surviving transition decides. Legacy picks 'tróng
    nằm' because 5/100 > 30000/1000000 -- the raw ratio ignores how much the
    denominator can be trusted. With bigram_conf_k forced on, the thin context
    shrinks toward the unigram and 'trong năm' wins.
    """
    uni = {"trong": 1000000, "tróng": 100, "năm": 5000, "nằm": 50, "x": 1}
    bi = {"tróng nằm": 5, "trong năm": 30000}
    r = Restorer(uni, CandidateIndex(uni), bi, bigram_conf_k=1000)
    assert r.restore("x trong nam") == "x trong năm"


def test_confidence_blend_zero_is_legacy():
    """bigram_conf_k=0 must reproduce the reference arithmetic exactly."""
    uni = {"trong": 1000000, "tróng": 100, "năm": 5000, "nằm": 50, "x": 1}
    bi = {"tróng nằm": 5, "trong năm": 30000}
    r = Restorer(uni, CandidateIndex(uni), bi, bigram_conf_k=0)
    assert r.restore("x trong nam") == "x tróng nằm"


def test_context_overrides_unigram():
    """'còn' is more common alone, but 'công ty' is a far stronger bigram."""
    uni = {"công": 1000, "ty": 500, "con": 10, "còn": 900}
    bi = {"công ty": 8000, "công còn": 1, "công con": 1}
    r = make_restorer(uni, bi)
    assert r.restore("cong con") == "công con"


def test_known_sentence():
    uni = {"tôi": 500, "toi": 1, "yêu": 400, "yeu": 1, "em": 900}
    bi = {"tôi yêu": 300, "yêu em": 250}
    r = make_restorer(uni, bi)
    assert r.restore("toi yeu em") == "tôi yêu em"


def test_case_preserved_positionally():
    uni = {"hà": 500, "nội": 400, "ha": 1, "noi": 1}
    bi = {"hà nội": 900}
    r = make_restorer(uni, bi)
    assert r.restore("Ha Noi") == "Hà Nội"


def test_unknown_token_passes_through():
    r = make_restorer({"con": 10}, {})
    assert r.restore("zzz") == "zzz"


def test_empty_input():
    r = make_restorer({"con": 10}, {})
    assert r.restore("") == ""


def test_token_count_never_changes():
    """A restorer must never add or drop tokens."""
    uni = {"con": 10, "còn": 5, "là": 9}
    r = make_restorer(uni, {"con là": 3})
    src = "con la"
    assert len(r.restore(src).split()) == len(src.split())


def test_punctuation_does_not_block_restoration():
    """Corpus keys are bare syllables; 'đồng.' must still resolve to 'đồng.'."""
    uni = {"đồng": 500, "dong": 1}
    r = make_restorer(uni, {})
    assert r.restore("dong.") == "đồng."
    assert r.restore("(dong)") == "(đồng)"


def test_punctuation_preserved_exactly():
    uni = {"tôi": 500, "toi": 1}
    r = make_restorer(uni, {})
    assert r.restore('toi,"') == 'tôi,"'


def test_leading_capital_preserved_with_punctuation():
    uni = {"đồng": 500, "dong": 1}
    r = make_restorer(uni, {})
    assert r.restore("Dong.") == "Đồng."


def test_punctuation_only_token_is_not_duplicated():
    r = make_restorer({"tôi": 500, "toi": 1, "yêu": 400, "yeu": 1}, {})
    assert r.restore("toi ... yeu") == "tôi ... yêu"
    assert r.restore("toi !!! yeu") == "tôi !!! yêu"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("TOI  YEU", "TÔI  YÊU"),
        ("TOI\tYEU", "TÔI\tYÊU"),
        ("  TOI YEU  ", "  TÔI YÊU  "),
        ("TOI\nYEU", "TÔI\nYÊU"),
    ],
)
def test_preserves_whitespace_and_token_case(source, expected):
    r = make_restorer({"tôi": 500, "toi": 1, "yêu": 400, "yeu": 1}, {})
    assert r.restore(source) == expected


@pytest.mark.parametrize("limit", [0, -1])
def test_rejects_nonpositive_candidate_limit(limit):
    uni = {"tôi": 500, "toi": 1}
    with pytest.raises(ValueError, match="max_candidates must be positive"):
        Restorer(uni, CandidateIndex(uni), {}, max_candidates=limit)


@pytest.mark.parametrize("limit", [1, None])
def test_accepts_positive_or_unlimited_candidate_limit(limit):
    uni = {"tôi": 500, "toi": 1}
    r = Restorer(uni, CandidateIndex(uni), {}, max_candidates=limit)
    assert r.restore("toi") == "tôi"


def test_low_count_candidates_do_not_walk_the_bigram_table():
    """A below-threshold right-hand candidate must not cause a trie lookup.

    Isolates the skip only: `toi` has count 1, so no `toi <something>` key may be
    requested. The chosen form is deliberately not asserted -- the first-column
    decision is governed by the unigram prior, which is out of scope here.
    """
    uni = {"tôi": 50_000, "toi": 1, "yêu": 50_000, "yeu": 1}
    bi = {"tôi yêu": 9_000, "toi yêu": 900_000}
    calls = []

    class CountingBi(dict):
        def get(self, key, default=0):
            calls.append(key)
            return super().get(key, default)

    # Threshold set explicitly: it is scaled from vocabulary size by default, and a
    # 4-word toy table yields 0, which would disable the skip under test.
    r = Restorer(
        uni,
        CandidateIndex(uni),
        CountingBi(bi),
        bigram_size=2,
        bigram_total=909_000,
        bigram_skip_below=20,
    )
    r.restore("toi yeu")
    assert calls, "expected the high-count candidate to still be looked up"
    assert not any(k.startswith("toi ") for k in calls), calls


def test_threshold_zero_disables_the_skip():
    """With the threshold off, every pair is looked up."""

    class CountingBi(dict):
        calls = 0

        def get(self, key, default=0):
            CountingBi.calls += 1
            return super().get(key, default)

    uni = {"tôi": 50_000, "toi": 1}
    bi = CountingBi({"toi toi": 5})
    r = Restorer(
        uni,
        CandidateIndex(uni),
        bi,
        bigram_size=1,
        bigram_total=5,
        bigram_skip_below=0,
    )
    r.restore("toi toi")
    assert CountingBi.calls > 0


# Bigram alone picks "chưởng": "chưởng nói" outweighs the left context, because
# the mass after "chương" goes to "chương trình". The trigram "ông chương nói"
# is the evidence a bigram cannot see.
_NAME_UNI = {"ông": 50_000, "chương": 40_000, "chưởng": 2_000, "nói": 30_000, "trình": 9_000}
_NAME_BI = {"ông chương": 400, "ông chưởng": 160, "chương nói": 5, "chưởng nói": 300}
_NAME_BI |= {"chương trình": 30_000}


def test_trigram_overrides_bigram_choice():
    plain = Restorer(_NAME_UNI, CandidateIndex(_NAME_UNI), _NAME_BI, bigram_conf_k=0)
    assert plain.restore("ong chuong noi") == "ông chưởng nói"
    tri = {"ông chương": 400, "ông chương nói": 300}
    r = Restorer(
        _NAME_UNI, CandidateIndex(_NAME_UNI), _NAME_BI, bigram_conf_k=0, trigram=tri, trigram_k=10
    )
    assert r.restore("Ong Chuong noi") == "Ông Chương nói"


def test_trigram_without_context_matches_bigram():
    """An empty trigram table must decode exactly like the bigram decoder."""
    uni = {"tôi": 500, "toi": 1, "yêu": 400, "yeu": 1, "em": 900, "ém": 3}
    bi = {"tôi yêu": 300, "yêu em": 250, "toi yêu": 2}
    plain = Restorer(uni, CandidateIndex(uni), bi)
    r = Restorer(uni, CandidateIndex(uni), bi, trigram={})
    for text in ("toi yeu em", "toi yeu em toi", "em", "toi yeu"):
        assert r.restore(text) == plain.restore(text)


def test_transition_row_matches_best_transition():
    r = Restorer(_NAME_UNI, CandidateIndex(_NAME_UNI), _NAME_BI)
    prev = ["chương", "chưởng"]
    for add_prior in (True, False):
        best, arg = r._best_transition(prev, [0.0, 0.0], "nói", add_prior)
        row = r._transition_row(prev, "nói", add_prior)
        assert (max(row), row.index(max(row))) == (best, arg)


def test_state_beam_must_be_positive():
    with pytest.raises(ValueError):
        Restorer({"a": 1}, CandidateIndex({"a": 1}), {}, state_beam=0)


def test_unknown_predecessor_restarts_on_unigram():
    """'Điều 7 cùa': after a number every candidate scored the same UNK, so the
    23-count "cùa quy" beat "của quy" (37,699 over 13.6M). The restart prior
    scores the word after an unknown token by its unigram, as at sentence start.
    """
    uni = {"của": 13_600_000, "cùa": 2_889, "cua": 900, "quy": 400_000}
    bi = {"cùa quy": 23, "của quy": 37_699}
    r = Restorer(uni, CandidateIndex(uni), bi, bigram_conf_k=1000)
    assert r.restore("7 cua quy") == "7 của quy"
    # conf_k=0 is the reference arithmetic, unchanged: plain UNK, rare pair wins.
    legacy = Restorer(uni, CandidateIndex(uni), bi, bigram_conf_k=0)
    assert legacy.restore("7 cua quy") == "7 cùa quy"


# "với chưởng" outweighs "với chương" in lowercase text; a capital in the
# middle of a sentence says the word is the name.
_CASE_UNI = {"nói": 30_000, "với": 10_000, "chương": 40_000, "chưởng": 2_000}
_CASE_BI = {"nói với": 900, "với chưởng": 500, "với chương": 50}


def _case_restorer(case, **kw):
    uni = _CASE_UNI
    return Restorer(
        uni, CandidateIndex(uni), _CASE_BI, bigram_conf_k=0, trigram={}, case_evidence=case, **kw
    )


def test_case_evidence_prefers_attested_name():
    case = {"chương": 1_000, "Chương": 5_000, "chưởng": 100}
    assert _case_restorer(None).restore("noi voi Chuong") == "nói với Chưởng"
    r = _case_restorer(case)
    assert r.restore("noi voi Chuong") == "nói với Chương"
    # No evidence for lowercase, ALL-CAPS, or sentence-initial capitals.
    assert r.restore("noi voi chuong") == "nói với chưởng"
    assert r.restore("noi voi CHUONG") == "nói với CHƯỞNG"
    assert r.restore("noi voi. Chuong") == "nói với. Chưởng"


def test_case_bigram_evidence_alone():
    r = _case_restorer({"với Chương": 1_000}, case_weight=0.0)
    assert r.restore("noi voi Chuong") == "nói với Chương"


def test_trigram_weight_one_is_plain_blend():
    tri = {"ông chương": 400, "ông chương nói": 300}
    args = (_NAME_UNI, CandidateIndex(_NAME_UNI), _NAME_BI)
    plain = Restorer(*args, bigram_conf_k=0, trigram=tri, trigram_k=10)
    r = Restorer(*args, bigram_conf_k=0, trigram=tri, trigram_k=10, trigram_weight=1.0)
    cols = [["ông"], ["chương", "chưởng"], ["nói"]]
    assert r._viterbi2(cols) == plain._viterbi2(cols) == ["ông", "chương", "nói"]
    # Weight 0 drops the trigram: back to the bigram choice.
    bigram_only = Restorer(*args, bigram_conf_k=0, trigram=tri, trigram_k=10, trigram_weight=0.0)
    assert bigram_only.restore("ong chuong noi") == "ông chưởng nói"


def test_unk_scale_scales_penalty():
    uni = {"a": 1}
    base = Restorer(uni, CandidateIndex(uni), {}, bigram_size=1, bigram_total=1)
    soft = Restorer(uni, CandidateIndex(uni), {}, bigram_size=1, bigram_total=1, unk_scale=0.5)
    assert soft._unk == pytest.approx(0.5 * base._unk)
    with pytest.raises(ValueError):
        Restorer(uni, CandidateIndex(uni), {}, unk_scale=0)


def test_trigram_hit_bonus_rewards_attested_trigram():
    """Bigram prefers "chưởng nói"; a bonus on the seen trigram flips it."""
    tri = {"ông chương": 400, "ông chưởng": 400, "ông chương nói": 1}
    args = (_NAME_UNI, CandidateIndex(_NAME_UNI), _NAME_BI)
    kw = {"bigram_conf_k": 0, "trigram": tri, "trigram_k": 1000}
    assert Restorer(*args, **kw).restore("ong chuong noi") == "ông chưởng nói"
    r = Restorer(*args, **kw, trigram_hit_bonus=10.0)
    assert r.restore("ong chuong noi") == "ông chương nói"
