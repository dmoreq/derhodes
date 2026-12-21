"""Tests for scripts/merge_corpus.py (imported by path; not a package)."""

import importlib.util
from pathlib import Path

from vndiacritics.data import parse_count_table

_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "merge_corpus", _ROOT / "scripts" / "merge_corpus.py"
)
mc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mc)


def test_merge_folds_tone_styles_into_one_key(tmp_path):
    a, b, out = tmp_path / "a", tmp_path / "b", tmp_path / "out"
    a.mkdir()
    b.mkdir()
    (a / "uni.tsv").write_text("hòa\t10\nhoàng\t3\n", encoding="utf-8")
    (b / "uni.tsv").write_text("hoà\t4\n", encoding="utf-8")
    (a / "bi.tsv").write_text("hoà giải\t2\n", encoding="utf-8")
    (b / "bi.tsv").write_text("hòa giải\t5\n", encoding="utf-8")
    (b / "case_bi.tsv").write_text("Uỷ ban\t7\n", encoding="utf-8")
    assert mc.main(["--inputs", str(a), str(b), "--outdir", str(out)]) == 0
    assert parse_count_table(out / "uni.tsv") == {"hòa": 14, "hoàng": 3}
    assert parse_count_table(out / "bi.tsv") == {"hòa giải": 7}
    assert parse_count_table(out / "case_bi.tsv") == {"Ủy ban": 7}
