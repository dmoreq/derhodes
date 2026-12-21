from vndiacritics.eval import score

# 3 tokens + 3 tokens = 6
GOLD = ["Tôi yêu em", "Hà Nội đẹp"]


def test_perfect_when_lowercased():
    pred = ["tôi yêu em", "hà nội đẹp"]
    r = score(GOLD, pred)
    assert r.accuracy == 1.0
    assert r.total == 6
    assert r.correct == 6


def test_counts_partial():
    pred = ["tôi yêu anh", "hà nội đẹp"]
    r = score(GOLD, pred)
    assert r.total == 6
    assert r.correct == 5
    assert round(r.accuracy, 4) == 0.8333


def test_skip_counted_not_dropped():
    pred = ["tôi yêu em", "hà nội"]
    r = score(GOLD, pred)
    assert r.skipped == 1
    assert r.total == 3


def test_skip_all_reports_zero_accuracy_not_crash():
    r = score(GOLD, ["x"])
    assert r.skipped == 2
    assert r.accuracy == 0.0


def test_normalize_accepts_tone_style_and_free_variants():
    gold = ["Hòa giải hằng ngày", "cám ơn đôi giày ở Hồng Kông."]
    pred = ["hoà giải hàng ngày", "cảm ơn đôi giầy ở hong kong."]
    strict = score(gold, pred)
    assert (strict.correct, strict.total) == (5, 11)
    r = score(gold, pred, normalize=True)
    assert (r.correct, r.total) == (11, 11)


def test_normalize_keeps_real_errors():
    # "hàng" is only free before ngày/năm/tháng/tuần; punctuation still counts.
    r = score(["hàng hóa tốt.", "hằng năm"], ["hằng hóa tốt", "hàng năm"], normalize=True)
    assert (r.correct, r.total) == (3, 5)


def test_normalize_refuses_case_grading():
    import pytest

    with pytest.raises(ValueError):
        score(GOLD, GOLD, case_sensitive=True, normalize=True)


def test_read_gold_drops_comment_lines():
    from vndiacritics.eval import read_gold

    text = "# header: license text.\n# === register: news ===\nTôi đi học. Anh về nhà\n"
    assert read_gold(text) == ["Tôi đi học", "Anh về nhà"]


def test_read_registers_groups_lines():
    from vndiacritics.eval import read_registers

    text = "# h\n\n# === register: legal ===\nĐiều một.\n# === register: chat ===\nỪ.\nVâng.\n"
    assert read_registers(text) == {"legal": ["Điều một."], "chat": ["Ừ.", "Vâng."]}


def test_bootstrap_ci_brackets_the_point_estimate():
    from vndiacritics.eval import bootstrap_ci

    rows = [(9, 10)] * 50 + [(10, 10)] * 50  # 95% overall
    lo, hi = bootstrap_ci(rows, reps=500)
    assert lo < 0.95 < hi and hi - lo < 0.03
    assert bootstrap_ci(rows, reps=500) == (lo, hi)  # seeded
