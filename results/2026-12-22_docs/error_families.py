"""Error families on ext-tune: the external gold minus sentences shared with nrl-ai.

Run from the repository root:
    PYTHONPATH=. python results/2026-12-22_docs/error_families.py
"""

import json
from collections import Counter

from bench.error_taxonomy import family
from derhodes.data import DATA_DIR
from derhodes.eval import read_registers, score
from derhodes.model import Model
from derhodes.normalize import strip_accent_keep_case

_SENTENCE_END = (".", "?", "!", "…", ":")


def _sentences(name: str) -> list[str]:
    registers = read_registers((DATA_DIR / name).read_text(encoding="utf-8"))
    return [s for lines in registers.values() for s in lines]


def _key(sentence: str) -> str:
    """Letters and digits only: nrl-ai holds UD-VTB tokenised, external detokenised."""
    return "".join(c for c in sentence.lower() if c.isalnum())


def _is_mid_sentence_capital(words: list[str], i: int) -> bool:
    w = words[i]
    return (
        i > 0 and w[:1].isupper() and not w.isupper() and not words[i - 1].endswith(_SENTENCE_END)
    )


def _errors(gold: list[str], pred: list[str]):
    for g, p in zip(gold, pred, strict=True):
        words = g.split()
        for i, (a, b) in enumerate(zip(words, p.split(), strict=True)):
            if a.lower() != b.lower():
                yield a, b, _is_mid_sentence_capital(words, i)


def main() -> None:
    nrl = {_key(s) for s in _sentences("eval_nrl.txt")}
    gold = [s for s in _sentences("eval_external.txt") if _key(s) not in nrl]
    model = Model.load()
    pred = [model.restore(strip_accent_keep_case(s)) for s in gold]
    result = score(gold, pred)

    errors = list(_errors(gold, pred))
    n = len(errors)
    families = Counter(family(a, b, "") for a, b, _ in errors)
    pairs = Counter((a.lower(), b.lower()) for a, b, _ in errors)
    capitals = sum(c for _, _, c in errors)
    out = {
        "gold": "ext-tune: eval_external.txt minus sentences shared with eval_nrl.txt",
        "sentences": len(gold),
        "tokens": result.total,
        "skipped": result.skipped,
        "accuracy": round(result.accuracy, 4),
        "errors": n,
        "families": {k: {"errors": v, "share": round(v / n, 3)} for k, v in families.most_common()},
        "mid_sentence_capitalised": {"errors": capitals, "share": round(capitals / n, 3)},
        "top_confusions": [
            {"gold": a, "output": b, "errors": c} for (a, b), c in pairs.most_common(12)
        ],
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
