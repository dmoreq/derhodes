"""Tests for the held-out and external golds: scripts/split_docs.py, make_eval.py, make_external_eval.py."""

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return mod


split_docs = _load("split_docs")
make_eval = _load("make_eval")
M = split_docs.DOC_MARK


def test_assign_is_deterministic_and_about_2_2_96():
    assert split_docs.assign("wiki", "Hà Nội") == split_docs.assign("wiki", "Hà Nội")
    c = Counter(split_docs.assign("wiki", str(i)) for i in range(20_000))
    assert 300 < c["test"] < 500 and 300 < c["dev"] < 500  # 2% of 20k = 400


def _ids_by_split(source: str, n: int = 400) -> dict[str, str]:
    """One document id per split, found by search (the hash decides)."""
    out: dict[str, str] = {}
    for i in range(n):
        out.setdefault(split_docs.assign(source, f"d{i}"), f"d{i}")
    return out


def test_split_file_keeps_documents_whole(tmp_path):
    ids = _ids_by_split("legal")
    src = tmp_path / "legal.docs.txt"
    src.write_text(
        "".join(f"{M}{ids[s]}\n{s} một\n{s} hai\n" for s in ("train", "dev", "test")),
        encoding="utf-8",
    )
    stats = split_docs.split_file(src, "legal", tmp_path / "out")
    train = (tmp_path / "out/legal.train.txt").read_text(encoding="utf-8")
    test = (tmp_path / "out/legal.test.txt").read_text(encoding="utf-8")
    assert train == "train một\ntrain hai\n"  # no markers in the counted text
    assert test == f"{M}{ids['test']}\ntest một\ntest hai\n"
    assert stats["docs"] == {"train": 1, "dev": 1, "test": 1}
    assert stats["lines"] == {"train": 2, "dev": 2, "test": 2}


def test_split_file_block_mode(tmp_path):
    src = tmp_path / "subtitles.txt"
    src.write_text("".join(f"dòng {i}\n" for i in range(1000)), encoding="utf-8")
    stats = split_docs.split_file(src, "subtitles", tmp_path / "out", block_lines=10)
    assert sum(stats["docs"].values()) == 100
    assert sum(stats["lines"].values()) == 1000
    for split in ("dev", "test"):
        text = (tmp_path / f"out/subtitles.{split}.txt").read_text(encoding="utf-8")
        assert text.count(M) == stats["docs"].get(split, 0)


def test_eligible_keeps_clean_vietnamese_only():
    ok = "Hà Nội là thủ đô của nước Cộng hòa Xã hội chủ nghĩa Việt Nam."
    assert make_eval.eligible(ok)
    assert not make_eval.eligible("Hà Nội là thủ đô.")  # under 6 tokens
    assert not make_eval.eligible("Xem &lt;ref&gt; nguồn tại trang chính thức của bộ")  # markup
    assert not make_eval.eligible("ĐIỀU 5 QUY ĐỊNH VỀ THỜI HẠN THỰC HIỆN HỢP ĐỒNG")  # all caps
    assert not make_eval.eligible("The Jewish Community in Kuppenheim was published in 1999.")
    assert not make_eval.eligible('Ông nói: "tôi sẽ đến vào ngày mai" rồi đi.')  # quotes, colon


def test_skeleton_collapses_templates_and_key_folds_case():
    a = make_eval.skeleton("Eucosmabraxas là một chi bướm đêm thuộc họ Geometridae.")
    b = make_eval.skeleton("Cryphia là một chi bướm đêm thuộc họ Noctuidae.")
    assert a == b
    assert make_eval.key("Vâng,  Cháu   biết rồi!") == make_eval.key("vâng, cháu biết rồi")
    assert make_eval.sentences("- Vâng, cháu biết. - Đi thôi!") == ["Vâng, cháu biết.", "Đi thôi!"]


def test_make_eval_drops_sentences_seen_in_train(tmp_path):
    seen = "Hợp đồng này được lập thành bốn bản có giá trị pháp lý như nhau."
    fresh = "Bên thuê có trách nhiệm bảo quản tài sản trong suốt thời gian thuê nhà."
    other = "Mọi tranh chấp được giải quyết thông qua thương lượng giữa hai bên ký kết."
    d = tmp_path / "split"
    d.mkdir()
    (d / "legal.train.txt").write_text(f"Điều 1. {seen.upper().lower()}\n", encoding="utf-8")
    (d / "legal.test.txt").write_text(f"{M}a\n{seen} {fresh}\n", encoding="utf-8")
    (d / "legal.dev.txt").write_text(f"{M}b\n{other}\n", encoding="utf-8")
    argv = [
        "--split-dir",
        str(d),
        "--outdir",
        str(tmp_path),
        "--sources",
        "legal",
        "--per-register",
        "5",
    ]
    assert make_eval.main(argv) == 0
    test = (tmp_path / "eval_test.txt").read_text(encoding="utf-8")
    assert fresh in test and seen not in test
    assert other in (tmp_path / "eval_dev.txt").read_text(encoding="utf-8")
    stats = json.loads((tmp_path / "eval_manifest.json").read_text())["stats"]
    assert stats["legal.test"]["dropped_in_train"] == 1
    assert stats["legal.test"]["written"] == 1


make_external_eval = _load("make_external_eval")


def test_detok_and_conllu_text_lines(tmp_path):
    assert make_external_eval.detok(" Hà Nội , ngày 5 . ") == "Hà Nội, ngày 5."
    f = tmp_path / "x.conllu"
    f.write_text("# sent_id = s1\n# text =Tôi đi học .\n1\tTôi\n\n", encoding="utf-8")
    assert list(make_external_eval.read_lines(f)) == ["Tôi đi học."]


def test_make_external_eval_pins_and_drops_train_sentences(tmp_path, monkeypatch):
    import gzip
    import hashlib

    seen = "Tôi không biết anh ấy đang nói về chuyện gì."
    fresh = "Mẹ tôi thường đi chợ vào mỗi buổi sáng sớm."
    news = "Thành phố đã khởi công xây dựng cây cầu mới bắc qua sông Hồng."
    gz = tmp_path / "t.txt.gz"
    gz.write_bytes(gzip.compress(f"{seen}\n{fresh}\n{fresh}\nAlo.\n".encode()))
    cu = tmp_path / "u.conllu"
    cu.write_text(f"# text ={news[:-1]} .\n", encoding="utf-8")
    pins = {p.name: ("unused", hashlib.sha256(p.read_bytes()).hexdigest()) for p in (gz, cu)}
    monkeypatch.setattr(make_external_eval, "FILES", pins)
    monkeypatch.setattr(
        make_external_eval, "SOURCES", {"tatoeba": ("conv", [gz.name]), "ud": ("news", [cu.name])}
    )
    nrl = tmp_path / "n.jsonl"
    nrl.write_text(json.dumps({"input": "x", "target": seen}) + "\n", encoding="utf-8")
    pins[nrl.name] = ("unused", hashlib.sha256(nrl.read_bytes()).hexdigest())
    monkeypatch.setattr(make_external_eval, "NRL", {nrl.name: "business (nrl-ai)"})
    split = tmp_path / "split"
    split.mkdir()
    for src in make_eval.REGISTERS:
        (split / f"{src}.train.txt").write_text(f"- {seen}\n", encoding="utf-8")
    argv = ["--split-dir", str(split), "--fetch-dir", str(tmp_path), "--outdir", str(tmp_path)]
    assert make_external_eval.main(argv) == 0
    text = (tmp_path / "eval_external.txt").read_text(encoding="utf-8")
    assert seen not in text and text.count(fresh) == 1 and news in text
    # nrl-ai is kept as published: the train sentence stays, and is counted.
    assert seen in (tmp_path / "eval_nrl.txt").read_text(encoding="utf-8")
    stats = json.loads((tmp_path / "eval_external_manifest.json").read_text())["stats"]
    assert stats["nrl"] == {nrl.name: {"sentences": 1, "in_train": 1}}
    assert stats["tatoeba"] == {
        "raw": 4,
        "eligible": 3,
        "unique": 2,
        "dropped_in_train": 1,
        "written": 1,
    }
    gz.write_bytes(b"tampered")
    with pytest.raises(SystemExit, match="sha256"):
        make_external_eval.fetch(gz.name, tmp_path)


export_dataset = _load("export_dataset")


def test_export_dataset_finds_documents_and_verifies_index(tmp_path):
    a = "Bên thuê có trách nhiệm bảo quản tài sản trong suốt thời gian thuê nhà."
    b = "Mọi tranh chấp được giải quyết thông qua thương lượng giữa hai bên ký kết."
    d = tmp_path / "split"
    d.mkdir()
    for split, text in (("dev", a), ("test", b)):
        (d / f"legal.{split}.txt").write_text(f"{M}doc-{split}\n{text}\n", encoding="utf-8")
        (tmp_path / f"eval_{split}.txt").write_text(
            f"# === register: official / legal ===\n{text}\n", encoding="utf-8"
        )
    index = tmp_path / "index.jsonl"
    argv = ["--data", str(tmp_path), "--split-dir", str(d), "--out", str(tmp_path / "b")]
    argv += ["--index", str(index)]
    assert export_dataset.main([*argv, "--write-index"]) == 0
    row = json.loads((tmp_path / "b" / "test.jsonl").read_text(encoding="utf-8"))
    assert row["doc_id"] == "doc-test" and row["target"] == b and row["input"].startswith("Moi")
    assert "Bên" not in index.read_text(encoding="utf-8")  # the index holds no text
    assert export_dataset.main(argv) == 0
    (tmp_path / "eval_test.txt").write_text(
        f"# === register: official / legal ===\n{b.replace('hai', 'các')}\n", encoding="utf-8"
    )
    (d / "legal.test.txt").write_text(f"{M}doc-test\n{b.replace('hai', 'các')}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="1 of 2 sentences differ"):
        export_dataset.main(argv)


def test_make_eval_skips_excluded_and_backfills(tmp_path):
    near = "Bên thuê có trách nhiệm bảo quản tài sản trong suốt thời gian thuê nhà."
    other = "Mọi tranh chấp được giải quyết thông qua thương lượng giữa hai bên ký kết."
    d = tmp_path / "split"
    d.mkdir()
    (d / "legal.train.txt").write_text("Điều 1.\n", encoding="utf-8")
    (d / "legal.test.txt").write_text(f"{M}a\n{near}\n{M}b\n{other}\n", encoding="utf-8")
    (d / "legal.dev.txt").write_text("", encoding="utf-8")
    exclude = tmp_path / "exclude.tsv"
    exclude.write_text(f"# header\n{make_eval.key_hash(near)}\tnear duplicate\n", encoding="utf-8")
    argv = ["--split-dir", str(d), "--outdir", str(tmp_path), "--sources", "legal"]
    assert make_eval.main([*argv, "--per-register", "1", "--exclude", str(exclude)]) == 0
    test = (tmp_path / "eval_test.txt").read_text(encoding="utf-8")
    assert near not in test and other in test
    stats = json.loads((tmp_path / "eval_manifest.json").read_text())["stats"]
    assert stats["legal.test"]["excluded"] == 1 and stats["legal.test"]["written"] == 1
