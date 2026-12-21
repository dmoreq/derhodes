"""Evaluate TaggerV2-Refine (2-pass iterative masked refinement, +0.06 MB) on all 5 golds.

Compares:
  1. Pass 1 greedy (single 83 MB model, no v4)
  2. Pass 1 + Pass 2 iterative (single 83 MB model, no v4, threshold tau tuned on ext-tune only)
  3. Pass 1 + Pass 2 + v4 Viterbi (Option 6+, aligned T=1.8, lam=5.0, B=16, tau=5.0)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

VN_ROOT = os.environ.get("VN_ROOT", "/content/repo")
sys.path.insert(0, os.path.join(VN_ROOT, "scripts"))
sys.path.insert(0, VN_ROOT)

from bench_opt8_lite import greedy_from_em, top_margin
from eval_v2 import load_eval_sets
from exp_opt6_zero import beam_opt6, scale_emissions
from lm_tok import BOS_ID, EOS_ID, PAD_ID, LMTokenizer
from tagger_v2 import K_MAX, build_tagger_tables
from train_tv2_refine import TaggerV2Refine

from vndiacritics.eval import score
from vndiacritics.model import Model
from vndiacritics.normalize import nfc, strip_accent, strip_accent_keep_case, to_old_tone_style
from vndiacritics.restore import Restorer


def load_refine(ckpt: str, lm_vocab: str, dev: torch.device):
    cfg = json.loads(Path(ckpt + ".json").read_text(encoding="utf-8"))
    tbl = build_tagger_tables(lm_vocab, K_MAX)
    tok = LMTokenizer(lm_vocab)
    net = TaggerV2Refine(
        n_keys=tbl["n_keys"],
        n_forms=tbl["n_forms"],
        cand=tbl["cand"],
        d=int(cfg.get("d", 512)),
        layers=int(cfg.get("layers", 8)),
        heads=int(cfg.get("heads", 8)),
        d_ff=int(cfg.get("d_ff", 1536)),
        max_len=int(cfg.get("max_len", 256)),
        dropout=0.0,
    )
    sd = torch.load(ckpt, map_location="cpu")
    net.load_state_dict({k: (v.half() if v.is_floating_point() else v) for k, v in sd.items()})
    net = net.to(device=dev, dtype=torch.float16)
    net.eval()
    return net, tbl, tok


def encode_srcs(tbl: dict, tok: LMTokenizer, srcs: list[str], max_len: int):
    split = Restorer._split_punct
    pids = tok.punct_ids
    key_to_kid = tbl["key_to_kid"]
    enc_all = []
    for s in srcs:
        keys, cases, wpos = [BOS_ID], [3], []
        for raw in s.split():
            ld, cr, tr = split(raw)
            for ch in ld:
                pid = pids.get(ch)
                if pid is not None:
                    keys.append(pid)
                    cases.append(3)
            if cr:
                c_nfc = nfc(cr)
                if not any(ch.isalpha() for ch in c_nfc):
                    keys.append(4)
                    cases.append(3)
                    wpos.append(None)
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
                    sk = strip_accent(to_old_tone_style(low))
                    kid = key_to_kid.get(sk)
                    if kid is None:
                        keys.append(3)
                        cases.append(cs)
                        wpos.append(None)
                    else:
                        wpos.append(len(keys))
                        keys.append(kid)
                        cases.append(cs)
            else:
                wpos.append(None)
            for ch in tr:
                pid = pids.get(ch)
                if pid is not None:
                    keys.append(pid)
                    cases.append(3)
        keys.append(EOS_ID)
        cases.append(3)
        enc_all.append((keys[:max_len], cases[:max_len], wpos))
    return enc_all


@torch.no_grad()
def run_two_pass(
    net: TaggerV2Refine,
    tbl: dict,
    tok: LMTokenizer,
    srcs: list[str],
    dev: torch.device,
    tau_lock: float = 3.0,
    batch_size: int = 64,
    only_pass1: bool = False,
):
    rows = tbl["rows"]
    cand = tbl["cand"].numpy()
    alpha_min = tbl["alpha_min_id"]
    n_forms = tbl["n_forms"]
    enc_all = encode_srcs(tbl, tok, srcs, net.max_len)

    def run_batch(idxs, rev_lists=None):
        max_l = max(len(enc_all[i][0]) for i in idxs)
        kk = torch.full((len(idxs), max_l), PAD_ID, dtype=torch.long)
        cc = torch.full((len(idxs), max_l), 3, dtype=torch.long)
        rf = (
            torch.full((len(idxs), max_l), n_forms, dtype=torch.long)
            if rev_lists is not None
            else None
        )
        for bi, orig_i in enumerate(idxs):
            k, c, _ = enc_all[orig_i]
            kk[bi, : len(k)] = torch.tensor(k, dtype=torch.long)
            cc[bi, : len(c)] = torch.tensor(c, dtype=torch.long)
            if rf is not None:
                rlist = rev_lists[bi]
                rf[bi, : len(rlist)] = torch.tensor(rlist, dtype=torch.long)
        kk_d, cc_d = kk.to(dev), cc.to(dev)
        rf_d = rf.to(dev) if rf is not None else None
        pos = torch.arange(max_l, device=dev).unsqueeze(0).expand(len(idxs), max_l)
        attn = (kk_d != PAD_ID)[:, None, None, :].expand(len(idxs), 1, max_l, max_l)
        eye = torch.eye(max_l, dtype=torch.bool, device=dev).view(1, 1, max_l, max_l)
        logits = net(kk_d, cc_d, pos=pos, attn_mask=attn | eye, reveal_fids=rf_d)
        return torch.log_softmax(logits.float(), dim=-1).cpu().numpy()

    # Pass 1 on all sentences
    em1 = [None] * len(srcs)
    pass2_indices = []
    pass2_revs = []
    for st in range(0, len(srcs), batch_size):
        idxs = list(range(st, min(st + batch_size, len(srcs))))
        lp = run_batch(idxs)
        for bi, orig_i in enumerate(idxs):
            k, _, wpos = enc_all[orig_i]
            row = []
            rev = [n_forms] * len(k)
            has_ambig = False
            for p in wpos:
                if p is None or p >= len(k) or k[p] < alpha_min:
                    row.append(None)
                    continue
                kid = k[p]
                flist = rows[kid]
                scores = {f: float(lp[bi, p, j]) for j, f in enumerate(flist)}
                row.append(scores)
                if not only_pass1:
                    best_j = int(np.argmax(lp[bi, p, : len(flist)]))
                    _, marg = top_margin(scores)
                    if marg > tau_lock:
                        fid = int(cand[kid, best_j])
                        if fid >= 0:
                            rev[p] = fid
                    else:
                        has_ambig = True
            em1[orig_i] = row
            if (not only_pass1) and has_ambig:
                pass2_indices.append(orig_i)
                pass2_revs.append(rev)

    if only_pass1 or not pass2_indices:
        return em1, 0.0

    # Pass 2 ONLY on sentences with ambiguous tokens (replaces logits at unrevealed positions)
    em2 = list(em1)
    for st in range(0, len(pass2_indices), batch_size):
        idxs = pass2_indices[st : st + batch_size]
        revs = pass2_revs[st : st + batch_size]
        lp = run_batch(idxs, revs)
        for bi, orig_i in enumerate(idxs):
            k, _, wpos = enc_all[orig_i]
            rev = revs[bi]
            row = list(em1[orig_i])
            for wi, p in enumerate(wpos):
                if p is None or p >= len(k) or k[p] < alpha_min:
                    continue
                # Only overwrite unrevealed (ambiguous) tokens; keep locked Pass 1 tokens intact
                if rev[p] >= n_forms:
                    flist = rows[k[p]]
                    row[wi] = {f: float(lp[bi, p, j]) for j, f in enumerate(flist)}
            em2[orig_i] = row
    pass2_pct = 100.0 * len(pass2_indices) / len(srcs)
    return em2, pass2_pct


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/content/models/tv2_refine_best.pt")
    ap.add_argument("--lm-vocab", default=os.path.join(VN_ROOT, "lm_vocab.json"))
    ap.add_argument("--vd-data", default=os.path.join(VN_ROOT, "v4_data"))
    ap.add_argument("--out", default="/content/opt6_refine_eval.json")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, tbl, tok = load_refine(args.ckpt, args.lm_vocab, dev)
    m = Model.load(args.vd_data)
    r = m._restorer
    sets_all = load_eval_sets()
    SETS = ["ext-tune", "dev", "test", "external", "nrl"]

    # Sweep tau_lock on ext-tune only
    G_tune = [g for v in sets_all["ext-tune"].values() for g in v]
    S_tune = [strip_accent_keep_case(g) for g in G_tune]
    em_p1, _ = run_two_pass(net, tbl, tok, S_tune, dev, only_pass1=True)
    sc_p1 = score(G_tune, greedy_from_em(S_tune, em_p1))
    print(
        f"Pass 1 greedy ext-tune: {sc_p1.accuracy * 100:.4f}% ({sc_p1.total - sc_p1.correct} err, skip={sc_p1.skipped})",
        flush=True,
    )

    best_tau = 3.0
    best_acc = 0.0
    tau_sweep = {}
    for tau_l in (1.5, 2.5, 3.5, 5.0, 7.0):
        em_2, p2_pct = run_two_pass(net, tbl, tok, S_tune, dev, tau_lock=tau_l)
        sc_2 = score(G_tune, greedy_from_em(S_tune, em_2))
        tau_sweep[str(tau_l)] = {
            "acc": round(sc_2.accuracy * 100.0, 4),
            "errs": sc_2.total - sc_2.correct,
            "pass2_pct": round(p2_pct, 1),
        }
        print(
            f"  Pass 2 tau_lock={tau_l:3.1f}: {sc_2.accuracy * 100:.4f}% ({sc_2.total - sc_2.correct} err, pass2={p2_pct:.1f}%)",
            flush=True,
        )
        if sc_2.accuracy > best_acc:
            best_acc = sc_2.accuracy
            best_tau = tau_l

    # One-shot eval across all 5 golds
    print(f"\n=== One-shot Eval (locked tau_lock={best_tau}) ===", flush=True)
    out = {
        "tau_lock": best_tau,
        "tau_sweep": tau_sweep,
        "evals": {"pass1_greedy": {}, "pass2_greedy_nov4": {}, "opt6_plus_v4_B16_t5": {}},
    }
    for nm in SETS:
        G = [g for v in sets_all[nm].values() for g in v]
        S = [strip_accent_keep_case(g) for g in G]

        t0 = time.perf_counter()
        em1, _ = run_two_pass(net, tbl, tok, S, dev, only_pass1=True)
        t1 = (time.perf_counter() - t0) * 1000.0 / len(S)
        s1 = score(G, greedy_from_em(S, em1))
        out["evals"]["pass1_greedy"][nm] = {
            "acc": round(s1.accuracy * 100.0, 4),
            "errs": s1.total - s1.correct,
            "skipped": s1.skipped,
            "ms": round(t1, 3),
        }

        t0 = time.perf_counter()
        em2, p2_pct = run_two_pass(net, tbl, tok, S, dev, tau_lock=best_tau)
        t2 = (time.perf_counter() - t0) * 1000.0 / len(S)
        s2 = score(G, greedy_from_em(S, em2))
        out["evals"]["pass2_greedy_nov4"][nm] = {
            "acc": round(s2.accuracy * 100.0, 4),
            "errs": s2.total - s2.correct,
            "skipped": s2.skipped,
            "pass2_pct": round(p2_pct, 1),
            "ms": round(t2, 3),
        }

        em_sc = scale_emissions(em2, 1.8)
        t0 = time.perf_counter()
        preds_v4 = [
            beam_opt6(r, s, e, beam_size=16, lam=5.0, oov_pen=-15.0, margin_tau=5.0)[0][0][0]
            for s, e in zip(S, em_sc)
        ]
        t_bm = (time.perf_counter() - t0) * 1000.0 / len(S)
        s3 = score(G, preds_v4)
        out["evals"]["opt6_plus_v4_B16_t5"][nm] = {
            "acc": round(s3.accuracy * 100.0, 4),
            "errs": s3.total - s3.correct,
            "skipped": s3.skipped,
            "ms": round(t2 + t_bm, 3),
        }

        print(
            f"  {nm:10s} | p1={s1.accuracy * 100:.2f}%({s1.total - s1.correct}, {t1:.2f}ms) "
            f"| p2_nov4={s2.accuracy * 100:.2f}%({s2.total - s2.correct}, p2={p2_pct:.1f}%, {t2:.2f}ms) "
            f"| opt6+v4={s3.accuracy * 100:.2f}%({s3.total - s3.correct}, skip={s3.skipped}, {t2 + t_bm:.2f}ms)",
            flush=True,
        )

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
