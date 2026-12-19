from vndiacritics.normalize import strip_accent


def test_strips_tone_marks():
    assert strip_accent("Tôi yêu Việt Nam") == "toi yeu viet nam"


def test_strips_d_stroke():
    assert strip_accent("Đồng") == "dong"
    assert strip_accent("đồng") == "dong"


def test_lowercases():
    assert strip_accent("HÀ NỘI") == "ha noi"


def test_handles_nfd_input():
    import unicodedata

    nfd = unicodedata.normalize("NFD", "Việt")
    assert strip_accent(nfd) == "viet"


def test_plain_ascii_unchanged():
    assert strip_accent("hello") == "hello"


def test_empty():
    assert strip_accent("") == ""


def test_old_tone_style_moves_open_oa_oe_uy():
    from vndiacritics.normalize import to_old_tone_style as old

    assert [old(w) for w in ["hoà", "thoả", "khoẻ", "thuỷ", "tuỳ", "hoạ"]] == [
        "hòa",
        "thỏa",
        "khỏe",
        "thủy",
        "tùy",
        "họa",
    ]


def test_old_tone_style_keeps_case_and_punctuation():
    from vndiacritics.normalize import to_old_tone_style as old

    assert old("Uỷ") == "Ủy"
    assert old("HOÀ,") == "HÒA,"


def test_old_tone_style_leaves_fixed_positions_alone():
    from vndiacritics.normalize import to_old_tone_style as old

    # final consonant, qu onset, 3-vowel cluster, other clusters, already old, typos
    for w in [
        "hoàng",
        "khuyến",
        "quý",
        "quỳ",
        "ngoài",
        "khuya",
        "của",
        "hòa",
        "gì",
        "qủa",
        "",
        "x",
    ]:
        assert old(w) == w
