"""Shared tokenizer for AccentedLM (data prep and inference).

Key invariance: punctuation is emitted as its own explicit token whether attached
("Hà Nội, ngày") or space-separated ("Hà Nội , ngày"), so tokenized UD-VTB
(literary_800) and detokenized prose produce identical LM token sequences.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("VN_ROOT", str(Path(__file__).resolve().parents[2])))
from vndiacritics.normalize import nfc, to_old_tone_style
from vndiacritics.restore import Restorer

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
NUM_ID = 4

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>", "<num>"]
PUNCT_TOKENS = [
    ",",
    ".",
    "?",
    "!",
    ":",
    ";",
    '"',
    "'",
    "(",
    ")",
    "-",
    "–",
    "…",
    "/",
    "%",
    "[",
    "]",
    "«",
    "»",
]
VOCAB_SIZE = 32768  # 5 specials + 19 puncts + 32744 words


def build_lm_vocab(uni_tsv: Path, out_path: Path, vocab_size: int = VOCAB_SIZE) -> dict:
    """Build lm_vocab.json from uni.tsv: top lowercase NFC old-tone-style forms."""
    counts: dict[str, int] = {}
    with open(uni_tsv, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            w = to_old_tone_style(nfc(parts[0]).lower())
            if not w or not any(ch.isalpha() for ch in w):
                continue
            try:
                c = int(parts[1])
            except ValueError:
                continue
            counts[w] = counts.get(w, 0) + c

    header = SPECIAL_TOKENS + PUNCT_TOKENS
    n_words = vocab_size - len(header)
    top_words = [w for w, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n_words]]
    itos = header + top_words
    data = {
        "vocab_size": len(itos),
        "specials": SPECIAL_TOKENS,
        "puncts": PUNCT_TOKENS,
        "tokens": itos,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


class LMTokenizer:
    def __init__(self, vocab_path: str | Path) -> None:
        data = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        self.itos: list[str] = data["tokens"]
        self.stoi: dict[str, int] = {t: i for i, t in enumerate(self.itos)}
        self.vocab_size: int = len(self.itos)
        self.punct_ids: dict[str, int] = {p: self.stoi[p] for p in data["puncts"]}
        self._split = Restorer._split_punct

    def encode(self, text: str, add_bos_eos: bool = True) -> tuple[list[int], list[int]]:
        """Encode sentence into (token_ids, case_ids).

        case_ids: 0=lower, 1=Title, 2=ALLCAPS, 3=other/punct/num/special.
        """
        toks: list[int] = [BOS_ID] if add_bos_eos else []
        cases: list[int] = [3] if add_bos_eos else []
        stoi = self.stoi
        pids = self.punct_ids
        split = self._split

        for raw in text.split():
            lead, core, trail = split(raw)
            if lead:
                for ch in lead:
                    pid = pids.get(ch)
                    if pid is not None:
                        toks.append(pid)
                        cases.append(3)
            if core:
                c_nfc = nfc(core)
                if not any(ch.isalpha() for ch in c_nfc):
                    toks.append(NUM_ID)
                    cases.append(3)
                else:
                    low = c_nfc.lower()
                    cs = (
                        0
                        if low == c_nfc
                        else (
                            2
                            if c_nfc.isupper() and len(c_nfc) > 1
                            else (1 if c_nfc[0].isupper() else 3)
                        )
                    )
                    key = to_old_tone_style(low)
                    toks.append(stoi.get(key, UNK_ID))
                    cases.append(cs)
            if trail:
                for ch in trail:
                    pid = pids.get(ch)
                    if pid is not None:
                        toks.append(pid)
                        cases.append(3)

        if add_bos_eos:
            toks.append(EOS_ID)
            cases.append(3)
        return toks, cases

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.itos[i] if 0 <= i < self.vocab_size else "<oob>" for i in ids)
