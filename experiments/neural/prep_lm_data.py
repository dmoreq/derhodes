"""Build strictly-decontaminated, punctuation-invariant training data for AccentedLM.

Steps:
1. Build lm_vocab.json (V=32,768) from .tmp/corpus_v4/data/uni.tsv
2. Verify <unk> rate on ext-tune alphabetic tokens (< 0.5% target)
3. Stream all 5 local raw sources with uniform cleanliness + eval-exclusion filter
   (excl_all.npz covering dev, test, external, nrl) and dedup by key hash
4. Shuffle deterministically, hold out 10,000 val sentences, pack into uint16/uint8
   flat arrays, print stats + 5 sample decoded sentences, compress + split into 20MB parts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/Users/quy.doan/Workspace/personal/vietnam-accent")

from lm_tok import UNK_ID, VOCAB_SIZE, LMTokenizer, build_lm_vocab

from vndiacritics.eval import read_registers
from vndiacritics.normalize import nfc, strip_accent
from vndiacritics.restore import Restorer

URL_RE = re.compile(r"https?://|www\.|\.com\b|@", re.IGNORECASE)
NONW_RE = re.compile(r"[\W_]+")
BAD_START = ("|", "<", "&", "{", "=", "#", "*", "!", "[")


def h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


def is_clean_and_decontam(
    line: str,
    ek: set[int],
    er: set[int],
    split_punct,
) -> int | None:
    s = line.strip()
    if not s or s.startswith(BAD_START) or URL_RE.search(s):
        return None
    toks = s.split()
    if not (4 <= len(toks) <= 80):
        return None
    alpha = acc = 0
    for t in toks:
        core = nfc(split_punct(t)[1])
        if not core or not any(ch.isalpha() for ch in core):
            continue
        alpha += 1
        low = core.lower()
        if low != strip_accent(low):
            acc += 1
    if not (4 <= alpha <= 64) or alpha < 0.75 * len(toks) or acc < 0.50 * alpha:
        return None
    w = NONW_RE.sub(" ", strip_accent(nfc(s).lower())).split()
    k = h64("".join(w))
    if k in ek:
        return -1  # eval match marker
    if len(w) >= 8:
        for i in range(len(w) - 7):
            if h64(" ".join(w[i : i + 8])) in er:
                return -1
    return k


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(".tmp/neural/lm"))
    ap.add_argument("--uni", type=Path, default=Path(".tmp/corpus_v4/data/uni.tsv"))
    ap.add_argument("--excl", type=Path, default=Path(".tmp/neural/lm/excl_all.npz"))
    ap.add_argument("--val-sents", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pack", action="store_true", help="Write lm_data.tgz + 20MB parts")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    vocab_path = args.out / "lm_vocab.json"
    if not vocab_path.exists():
        print(f"Building {vocab_path} from {args.uni} ...", flush=True)
        build_lm_vocab(args.uni, vocab_path, VOCAB_SIZE)
    tok = LMTokenizer(vocab_path)
    print(
        f"Loaded vocab size={tok.vocab_size}, alpha_min_id={len(tok.itos) - (tok.vocab_size - 24)}",
        flush=True,
    )

    # Verify <unk> rate on ext-tune alphabetic tokens
    eval_dir = Path("vndiacritics/data")
    key_fn = lambda s: NONW_RE.sub("", strip_accent(s).lower())
    nrl = read_registers((eval_dir / "eval_nrl.txt").read_text(encoding="utf-8"))
    nk = {key_fn(s) for v in nrl.values() for s in v}
    ext = read_registers((eval_dir / "eval_external.txt").read_text(encoding="utf-8"))
    ext_tune = [s for v in ext.values() for s in v if key_fn(s) not in nk]
    alpha_tot = alpha_unk = 0
    for s in ext_tune:
        ids, cs = tok.encode(s, add_bos_eos=False)
        for tid, cid in zip(ids, cs):
            if cid < 3:
                alpha_tot += 1
                if tid == UNK_ID:
                    alpha_unk += 1
    unk_rate = alpha_unk / max(alpha_tot, 1)
    print(
        f"ext-tune alpha UNK rate: {alpha_unk}/{alpha_tot} = {unk_rate:.4%} (coverage {1 - unk_rate:.4%})",
        flush=True,
    )
    if unk_rate > 0.01:
        print("ERROR: UNK rate > 1.0%!", flush=True)
        return 2

    # Verify punctuation invariance on ext-tune
    p_tok = re.compile(r"([,.!?;:…\"'()\[\]])")
    inv_ok = inv_tot = 0
    for s in ext_tune[:500]:
        s2 = " ".join(p_tok.sub(r" \1 ", s).split())
        if tok.encode(s) == tok.encode(s2):
            inv_ok += 1
        inv_tot += 1
    print(f"Punctuation-invariance check: {inv_ok}/{inv_tot} exact matches", flush=True)

    # Load exclusion hashes
    ex = np.load(args.excl)
    ek = set(ex["keys"].tolist())
    er = set(ex["runs"].tolist())
    print(f"Loaded exclusion hashes: keys={len(ek):,}, runs={len(er):,}", flush=True)

    # Balanced source caps (keep total ~9.5M sentences for ~220-260MB compressed upload)
    sources = [
        ("web", Path(".tmp/web/web_text.txt"), 3_600_000, 1),
        ("voa", Path(".tmp/corpus_v2/split/voa.train.txt"), 2_000_000, 1),
        ("subtitles", Path(".tmp/corpus_v2/split/subtitles.train.txt"), 1_500_000, 1),
        ("wiki", Path(".tmp/corpus_v2/split/wiki.train.txt"), 1_400_000, 1),
        ("legal", Path(".tmp/corpus_v2/split/legal.train.txt"), 1_000_000, 1),
    ]

    split_punct = Restorer._split_punct
    seen: set[int] = set()
    kept_lines: list[tuple[str, str]] = []  # (src, line)
    dropped_eval = 0
    dropped_dup = 0
    counts: dict[str, int] = {}
    t0 = time.time()

    for name, path, cap, _ in sources:
        src_kept = 0
        src_eval = 0
        src_t0 = time.time()
        last = src_t0
        # For large files, stride deterministically if we just read top? No, read sequentially up to cap
        # with simple check (sources are already randomized or doc-ordered; use stride for wiki/legal/subtitles!)
        stride = 1
        if name == "subtitles":
            stride = 4
        elif name == "wiki":
            stride = 2
        elif name == "legal":
            stride = 4
        with open(path, encoding="utf-8") as fh:
            for idx, raw in enumerate(fh):
                if stride > 1 and (idx % stride) != 0:
                    continue
                k = is_clean_and_decontam(raw, ek, er, split_punct)
                if k is None:
                    continue
                if k == -1:
                    dropped_eval += 1
                    src_eval += 1
                    continue
                if k in seen:
                    dropped_dup += 1
                    continue
                seen.add(k)
                kept_lines.append((name, raw.strip()))
                src_kept += 1
                if time.time() - last > 30:
                    last = time.time()
                    print(
                        f"  [{name}] {src_kept:,}/{cap:,} kept, eval_drop={src_eval:,} ({time.time() - src_t0:.0f}s)",
                        flush=True,
                    )
                if src_kept >= cap:
                    break
        counts[name] = src_kept
        print(
            f"  [{name}] DONE {src_kept:,} kept, eval_drop={src_eval:,} ({time.time() - src_t0:.0f}s)",
            flush=True,
        )

    total_sents = len(kept_lines)
    print(
        f"\nTotal kept={total_sents:,}, eval_drop={dropped_eval:,}, dup_drop={dropped_dup:,}, elapsed={time.time() - t0:.0f}s",
        flush=True,
    )
    for k, v in counts.items():
        print(f"  {k:12s}: {v:10,} ({v / max(total_sents, 1):.1%})", flush=True)

    # Shuffle deterministically and encode into flat uint16/uint8 buffers
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(total_sents)
    val_idx = order[: args.val_sents]
    tr_idx = order[args.val_sents :]

    def encode_to_files(indices: np.ndarray, prefix: str) -> int:
        tok_path = args.out / f"{prefix}_toks.bin"
        case_path = args.out / f"{prefix}_case.bin"
        n_tok = 0
        t_buf: list[int] = []
        c_buf: list[int] = []
        samples: list[str] = []
        flush_every = 1_000_000
        with open(tok_path, "wb") as ft, open(case_path, "wb") as fc:
            for j, ii in enumerate(indices):
                _, line = kept_lines[int(ii)]
                ids, cs = tok.encode(line, add_bos_eos=True)
                if j < 5 and prefix == "train":
                    samples.append(tok.decode(ids))
                t_buf.extend(ids)
                c_buf.extend(cs)
                n_tok += len(ids)
                if len(t_buf) >= flush_every:
                    np.asarray(t_buf, dtype=np.uint16).tofile(ft)
                    np.asarray(c_buf, dtype=np.uint8).tofile(fc)
                    t_buf.clear()
                    c_buf.clear()
            if t_buf:
                np.asarray(t_buf, dtype=np.uint16).tofile(ft)
                np.asarray(c_buf, dtype=np.uint8).tofile(fc)
        if samples:
            print("\nSample encoded train sentences:")
            for s in samples:
                print(" ", s[:140])
        return n_tok

    n_val_tok = encode_to_files(val_idx, "val")
    n_tr_tok = encode_to_files(tr_idx, "train")
    meta = {
        "vocab_size": tok.vocab_size,
        "train_sents": len(tr_idx),
        "val_sents": len(val_idx),
        "train_tokens": n_tr_tok,
        "val_tokens": n_val_tok,
        "sources": counts,
        "eval_dropped": dropped_eval,
        "dup_dropped": dropped_dup,
        "ext_tune_unk_rate": round(unk_rate, 6),
    }
    (args.out / "lm_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"\nMeta: {json.dumps(meta)}", flush=True)

    # Report sizes
    for fn in ("train_toks.bin", "train_case.bin", "val_toks.bin", "val_case.bin"):
        p = args.out / fn
        print(f"  {fn}: {p.stat().st_size / 1e6:.1f} MB", flush=True)

    if args.pack:
        # Pack case arrays as 2-bit (4 cases per byte) or just gzip inside tar
        tgz = args.out / "lm_data.tgz"
        print(f"Compressing into {tgz} ...", flush=True)
        with tarfile.open(tgz, "w:gz", compresslevel=3) as tf:
            for fn in (
                "lm_vocab.json",
                "lm_meta.json",
                "train_toks.bin",
                "train_case.bin",
                "val_toks.bin",
                "val_case.bin",
            ):
                tf.add(args.out / fn, arcname=fn)
        sz_mb = tgz.stat().st_size / 1e6
        print(f"Compressed size: {sz_mb:.1f} MB", flush=True)
        # Split into 20MB chunks
        for old in args.out.glob("lm_data.tgz.part_*"):
            old.unlink()
        chunk = 20 * 1024 * 1024
        with open(tgz, "rb") as fh:
            idx = 0
            while True:
                buf = fh.read(chunk)
                if not buf:
                    break
                part = args.out / f"lm_data.tgz.part_{idx:02d}"
                part.write_bytes(buf)
                idx += 1
        print(f"Split into {idx} parts (20 MB each max)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
