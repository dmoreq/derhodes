"""Exp B: Compact binary/trie replacement for uni.tsv + CandidateIndex on Apple M3.

Builds .tmp/corpus_v4/uni_compact.npz (marisa_trie + uint32 counts + CSR candidate index)
and measures exact cold-load time, peak RSS, and lookup speed vs vndiacritics load_unigram.
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

import marisa_trie
import numpy as np

ROOT = Path(os.environ.get("VN_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))

from vndiacritics.data import load_unigram
from vndiacritics.index import CandidateIndex
from vndiacritics.normalize import strip_accent, to_old_tone_style

VD_DATA = ROOT / ".tmp/corpus_v4/data"
OUT_DIR = ROOT / ".tmp/corpus_v4/compact"


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0**2)


def build_compact(min_count: int = 2) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    uni = load_unigram(VD_DATA / "uni.tsv")
    t_uni = time.perf_counter() - t0
    rss_after_uni = rss_mb()

    t0 = time.perf_counter()
    _ = CandidateIndex(uni)
    t_idx = time.perf_counter() - t0
    rss_after_idx = rss_mb()

    # Keep tokens with count >= min_count (drops rare web typos/garbage while keeping all valid Vietnamese forms)
    kept = [(w, c) for w, c in uni.items() if c >= min_count]
    kept.sort(key=lambda x: x[0])
    words = [w for w, _ in kept]
    # counts re-ordered below to match marisa_trie word ID order

    # Build key -> top-16 candidate IDs using compact CSR arrays
    groups: dict[str, list[tuple[int, int]]] = {}
    for wid, (w, c) in enumerate(kept):
        k = strip_accent(to_old_tone_style(w))
        groups.setdefault(k, []).append((c, wid))
    keys = sorted(groups.keys())
    offsets = np.zeros(len(keys) + 1, dtype=np.uint32)
    cands_list: list[int] = []
    for i, k in enumerate(keys):
        top = sorted(groups[k], key=lambda x: -x[0])[:16]
        cands_list.extend(wid for _, wid in top)
        offsets[i + 1] = len(cands_list)
    # cands_list re-ordered below to match marisa_trie key ID order

    word_trie = marisa_trie.Trie(words)
    key_trie = marisa_trie.Trie(keys)
    # Re-order counts to match marisa_trie word ID order
    re_counts = np.zeros(len(words), dtype=np.uint32)
    for w, c in kept:
        re_counts[word_trie[w]] = c
    # Re-order CSR to match marisa_trie key ID order and word IDs
    re_offsets = np.zeros(len(keys) + 1, dtype=np.uint32)
    re_cands: list[int] = []
    key_pairs = [(key_trie[k], k) for k in keys]
    key_pairs.sort()
    for i, (_, k) in enumerate(key_pairs):
        top = sorted(groups[k], key=lambda x: -x[0])[:16]
        re_cands.extend(word_trie[kept[wid][0]] for _, wid in top)
        re_offsets[i + 1] = len(re_cands)

    word_trie.save(str(OUT_DIR / "uni_words.trie"))
    key_trie.save(str(OUT_DIR / "uni_keys.trie"))
    np.save(OUT_DIR / "uni_counts.npy", re_counts)
    np.save(OUT_DIR / "cand_offsets.npy", re_offsets)
    np.save(OUT_DIR / "cand_wids.npy", np.array(re_cands, dtype=np.uint32))

    # Disk sizes
    disk_mb = sum(p.stat().st_size for p in OUT_DIR.iterdir()) / (1024.0**2)
    orig_mb = (VD_DATA / "uni.tsv").stat().st_size / (1024.0**2)
    return {
        "orig_uni_tsv_mb": round(orig_mb, 2),
        "compact_dir_mb": round(disk_mb, 2),
        "orig_vocab": len(uni),
        "kept_vocab": len(words),
        "n_keys": len(keys),
        "min_count": min_count,
        "orig_load_uni_s": round(t_uni, 2),
        "orig_build_idx_s": round(t_idx, 2),
        "orig_total_s": round(t_uni + t_idx, 2),
        "orig_rss_after_uni_mb": round(rss_after_uni, 1),
        "orig_rss_after_idx_mb": round(rss_after_idx, 1),
    }


def bench_compact_load() -> dict:
    """Spawn a clean subprocess to measure TRUE cold-load time & peak RSS of compact mmap loader."""
    import subprocess

    code = f"""
import resource, time, marisa_trie, numpy as np
t0 = time.perf_counter()
wt = marisa_trie.Trie().load({str(OUT_DIR / "uni_words.trie")!r})
kt = marisa_trie.Trie().load({str(OUT_DIR / "uni_keys.trie")!r})
counts = np.load({str(OUT_DIR / "uni_counts.npy")!r}, mmap_mode='r')
offs = np.load({str(OUT_DIR / "cand_offsets.npy")!r}, mmap_mode='r')
cwids = np.load({str(OUT_DIR / "cand_wids.npy")!r}, mmap_mode='r')
# Quick lookup warmup
for k in ('viet', 'nam', 'chao', 'ban', 'nguoi', 'thanh'):
    kid = kt.get(k)
    if kid is not None:
        _ = [(wt.restore_key(int(cwids[j])), int(counts[cwids[j]])) for j in range(int(offs[kid]), int(offs[kid+1]))]
dt = time.perf_counter() - t0
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 2)
print(f"{{dt:.4f}} {{rss:.1f}}")
"""
    out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    dt_s, rss_v = out.split()
    return {"compact_load_s": float(dt_s), "compact_max_rss_mb": float(rss_v)}


def main() -> int:
    stats = build_compact(min_count=2)
    stats.update(bench_compact_load())
    print(json.dumps(stats, indent=2), flush=True)
    out_p = ROOT / "results/2026-12-21_opt6_opt8/exp_opt6_mmap_m3.json"
    out_p.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
