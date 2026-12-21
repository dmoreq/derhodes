"""Evaluate matrix options 2, 5, 6, 7, 8 (B=32 & B=16) across all 5 golds with
steady-state (models pre-loaded, no disk I/O) latency measurements.

Usage (on Colab T4):
  VN_ROOT=/content/repo VD_DATA=/content/repo/v4_data python3 /content/fill_matrix.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

VN_ROOT = os.environ.get("VN_ROOT", "/content/repo")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neural"))
sys.path.insert(0, VN_ROOT)

from eval_v2 import load_eval_sets
from rescore import (
    beam_hypotheses,
    build_feature_matrices,
    compute_emissions_v2,
    load_lm,
    load_tagger_v2,
    score_lm_features,
    score_subset,
)

from vndiacritics.eval import score
from vndiacritics.model import Model
from vndiacritics.normalize import strip_accent_keep_case
from vndiacritics.restore import Restorer

SETS = ["ext-tune", "dev", "test", "external", "nrl"]
TV2_CKPT = os.environ.get("TV2_CKPT", "/content/models/tagger_v2_best.pt")
L2R_CKPT = os.environ.get("L2R_CKPT", "/content/models/lm_l2r_best.pt")
R2L_CKPT = os.environ.get("R2L_CKPT", "/content/models/lm_r2l_best.pt")
LM_VOCAB = os.environ.get("LM_VOCAB", os.path.join(VN_ROOT, "lm_vocab.json"))
VD_DATA = os.environ.get("VD_DATA", os.path.join(VN_ROOT, "v4_data"))

# Locked weights from Stage 3 ext-tune tuning (tv2_big_best was 0.00 in all three)
W_OPT6 = np.array([2.94, 0.91], dtype=np.float64)  # tv2, ng
W_OPT7 = np.array([1.48, 1.16, 1.76, 2.34], dtype=np.float64)  # tv2, ng, l2r_tok, l2r_case
W_OPT8 = np.array(
    [1.62, 1.06, 1.35, 1.05, 1.38, 0.95], dtype=np.float64
)  # tv2, ng, l2r_tok, l2r_case, r2l_tok, r2l_case


def greedy_from_em(S: list[str], em_list: list[list[dict[str, float] | None]]) -> list[str]:
    out = []
    for s_txt, e_row in zip(S, em_list):
        words = []
        for i, tk in enumerate(s_txt.split()):
            ld, _, tr = Restorer._split_punct(tk)
            if i < len(e_row) and e_row[i]:
                bf = max(e_row[i], key=e_row[i].get)
                words.append(Restorer._reapply_case(tk, ld + bf + tr))
            else:
                words.append(tk)
        out.append(" ".join(words))
    return out


def fmt_sc(name: str, sc, ms_per_s: float) -> str:
    return f"{name}: {sc.accuracy:.2%} ({sc.total - sc.correct} err, skip={sc.skipped}, {ms_per_s:.2f}ms/s)"


def main() -> int:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev} | VD_DATA: {VD_DATA}", flush=True)

    sets_all = load_eval_sets()
    data_GS = {}
    for nm in SETS:
        G = [g for v in sets_all[nm].values() for g in v]
        S = [strip_accent_keep_case(g) for g in G]
        data_GS[nm] = (G, S)

    # Load v4 n-gram model
    m = Model.load(VD_DATA)
    r = m._restorer

    # Option 2b: v4 bigram only (disable trigram temporarily)
    print("\n=== Option 2b: v4 bigram only (CPU) ===", flush=True)
    saved_tri = r._tri
    r._tri = None
    for nm in SETS:
        G, S = data_GS[nm]
        t0 = time.perf_counter()
        P = [m.restore(s) for s in S]
        dt = (time.perf_counter() - t0) * 1000 / len(S)
        print("  " + fmt_sc(nm, score(G, P), dt), flush=True)
    r._tri = saved_tri

    # Option 2: v4 trigram + case (CPU, K=10 default)
    print("\n=== Option 2: v4 trigram + case, K=10 (CPU) ===", flush=True)
    for nm in SETS:
        G, S = data_GS[nm]
        t0 = time.perf_counter()
        P = [m.restore(s) for s in S]
        dt = (time.perf_counter() - t0) * 1000 / len(S)
        print("  " + fmt_sc(nm, score(G, P), dt), flush=True)

    # Pre-load all 3 neural models into GPU VRAM for steady-state timing
    print("\nLoading TaggerV2, AccentedLM-L2R, AccentedLM-R2L into VRAM...", flush=True)
    net_tv2, tbl_tv2, tok_tv2 = load_tagger_v2(TV2_CKPT, LM_VOCAB, dev)
    lm_l2r, tok_l2r, rev_l2r, _, _ = load_lm(L2R_CKPT, LM_VOCAB, dev)
    lm_r2l, tok_r2l, rev_r2l, _, _ = load_lm(R2L_CKPT, LM_VOCAB, dev)

    # Warmup GPU
    _ = compute_emissions_v2(
        net_tv2, tbl_tv2, tok_tv2, data_GS["ext-tune"][1][:64], dev, batch_size=64
    )
    if dev.type == "cuda":
        torch.cuda.synchronize()

    results = {
        k: {}
        for k in (
            "opt5_tv2_greedy",
            "opt6_tv2_v4",
            "opt7_tv2_v4_l2r_b32",
            "opt8_tv2_v4_l2r_r2l_b32",
            "opt8_tv2_v4_l2r_r2l_b16",
        )
    }

    for nm in SETS:
        G, S = data_GS[nm]
        n = len(S)
        idx_all = list(range(n))

        # 1. TaggerV2 emissions + greedy (Option 5)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        em2 = compute_emissions_v2(net_tv2, tbl_tv2, tok_tv2, S, dev, batch_size=64)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_em2 = (time.perf_counter() - t0) * 1000 / n
        P_opt5 = greedy_from_em(S, em2)
        results["opt5_tv2_greedy"][nm] = (score(G, P_opt5), t_em2)

        # 2. Beam B=32 (used for Options 6, 7, 8 B=32)
        t0 = time.perf_counter()
        hyps32 = [beam_hypotheses(r, s, e2, [e2], beam_size=32) for s, e2 in zip(S, em2)]
        t_beam32 = (time.perf_counter() - t0) * 1000 / n

        # 3. L2R scoring (B=32)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        lf_l2r_32, _ = score_lm_features(lm_l2r, tok_l2r, rev_l2r, hyps32, dev, batch_size=64)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_l2r32 = (time.perf_counter() - t0) * 1000 / n

        # 4. R2L scoring (B=32)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        lf_r2l_32, _ = score_lm_features(lm_r2l, tok_r2l, rev_r2l, hyps32, dev, batch_size=64)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_r2l32 = (time.perf_counter() - t0) * 1000 / n

        mats6, _ = build_feature_matrices(hyps32, ["tv2"], [], [])
        sc6, _ = score_subset(G, hyps32, mats6, W_OPT6, idx_all)
        results["opt6_tv2_v4"][nm] = (sc6, t_em2 + t_beam32)

        mats7, _ = build_feature_matrices(hyps32, ["tv2"], [lf_l2r_32], ["l2r"])
        sc7, _ = score_subset(G, hyps32, mats7, W_OPT7, idx_all)
        results["opt7_tv2_v4_l2r_b32"][nm] = (sc7, t_em2 + t_beam32 + t_l2r32)

        mats8, _ = build_feature_matrices(hyps32, ["tv2"], [lf_l2r_32, lf_r2l_32], ["l2r", "r2l"])
        sc8_32, _ = score_subset(G, hyps32, mats8, W_OPT8, idx_all)
        results["opt8_tv2_v4_l2r_r2l_b32"][nm] = (sc8_32, t_em2 + t_beam32 + t_l2r32 + t_r2l32)

        # 5. Option 8 (B=16): measure real B=16 beam + LM timing
        t0 = time.perf_counter()
        hyps16 = [beam_hypotheses(r, s, e2, [e2], beam_size=16) for s, e2 in zip(S, em2)]
        t_beam16 = (time.perf_counter() - t0) * 1000 / n
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        lf_l2r_16, _ = score_lm_features(lm_l2r, tok_l2r, rev_l2r, hyps16, dev, batch_size=64)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_l2r16 = (time.perf_counter() - t0) * 1000 / n
        t0 = time.perf_counter()
        lf_r2l_16, _ = score_lm_features(lm_r2l, tok_r2l, rev_r2l, hyps16, dev, batch_size=64)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_r2l16 = (time.perf_counter() - t0) * 1000 / n
        mats8_16, _ = build_feature_matrices(
            hyps16, ["tv2"], [lf_l2r_16, lf_r2l_16], ["l2r", "r2l"]
        )
        sc8_16, _ = score_subset(G, hyps16, mats8_16, W_OPT8, idx_all)
        results["opt8_tv2_v4_l2r_r2l_b16"][nm] = (sc8_16, t_em2 + t_beam16 + t_l2r16 + t_r2l16)

        print(
            f"Done {nm} ({n} sents): em2={t_em2:.2f} b32={t_beam32:.2f} l2r32={t_l2r32:.2f} r2l32={t_r2l32:.2f} b16={t_beam16:.2f} l2r16={t_l2r16:.2f} r2l16={t_r2l16:.2f}",
            flush=True,
        )

    print("\n=== SUMMARY (steady-state VRAM, models pre-loaded) ===", flush=True)
    for opt, d in results.items():
        print(f"\n[{opt}]", flush=True)
        for nm in SETS:
            sc, ms = d[nm]
            print("  " + fmt_sc(nm, sc, ms), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
