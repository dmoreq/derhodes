"""Stage 3 multi-model N-best beam rescorer.

Supports:
  - Multiple punct-aware TaggerV2 models via --taggers-v2 path1,path2 (loaded sequentially
    to minimize VRAM; beam generated from the average of TaggerV2 models when provided)
  - Optional legacy big_final.pt tagger (--tagger) for comparison / fallback
  - Multiple AccentedLMs via --lms path1,path2,... (loaded sequentially with adaptive
    batch_size: 32 for d>=768, 64 otherwise; zero CUDA OOM warnings)
  - Smooth expected-accuracy Adam optimizer + fine coordinate polish on ext-tune ONLY,
    validated via 5-fold sentence-level cross-validation
  - Beam size comparison (B=32/64) and one-shot grading on all 5 golds.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

VN_ROOT = os.environ.get("VN_ROOT", str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, VN_ROOT)

from eval_v2 import (
    _case_bonuses_for_active,
    average_emissions,
    compute_emissions,
    load_eval_sets,
    load_tagger,
    make_union_cols,
)
from lm_model import AccentedLM
from lm_tok import BOS_ID, EOS_ID, PAD_ID, LMTokenizer
from tagger_v2 import K_MAX, TaggerV2, build_tagger_tables

from vndiacritics.eval import score
from vndiacritics.model import Model
from vndiacritics.normalize import nfc, strip_accent, strip_accent_keep_case, to_old_tone_style
from vndiacritics.restore import Restorer


def load_tagger_v2(
    ckpt_path: str, lm_vocab_path: str, dev: torch.device
) -> tuple[TaggerV2, dict, LMTokenizer]:
    cfg_path = ckpt_path + ".json"
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8")) if Path(cfg_path).exists() else {}
    tbl = build_tagger_tables(lm_vocab_path, K_MAX)
    tok = LMTokenizer(lm_vocab_path)
    net = TaggerV2(
        n_keys=tbl["n_keys"],
        n_forms=tbl["n_forms"],
        cand=tbl["cand"],
        d=int(cfg.get("d", 512)),
        layers=int(cfg.get("layers", 8)),
        heads=int(cfg.get("heads", 8)),
        d_ff=int(cfg.get("d_ff", 1536)),
        max_len=int(cfg.get("max_len", 256)),
        dropout=0.0,
    ).to(dev)
    sd = torch.load(ckpt_path, map_location=dev)
    net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
    net.eval()
    return net, tbl, tok


@torch.no_grad()
def compute_emissions_v2(
    net: TaggerV2,
    tbl: dict,
    tok: LMTokenizer,
    srcs: list[str],
    dev: torch.device,
    batch_size: int = 128,
) -> list[list[dict[str, float] | None]]:
    split = Restorer._split_punct
    pids = tok.punct_ids
    key_to_kid = tbl["key_to_kid"]
    rows = tbl["rows"]
    alpha_min = tbl["alpha_min_id"]
    out: list[list[dict[str, float] | None]] = []

    enc_all = []
    for s in srcs:
        word_toks = s.split()
        keys = [BOS_ID]
        cases = [3]
        word_pos: list[int | None] = []
        for raw in word_toks:
            lead, core, trail = split(raw)
            for ch in lead:
                pid = pids.get(ch)
                if pid is not None:
                    keys.append(pid)
                    cases.append(3)
            if core:
                c_nfc = nfc(core)
                if not any(ch.isalpha() for ch in c_nfc):
                    keys.append(4)
                    cases.append(3)
                    word_pos.append(None)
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
                        word_pos.append(None)
                    else:
                        word_pos.append(len(keys))
                        keys.append(kid)
                        cases.append(cs)
            else:
                word_pos.append(None)
            for ch in trail:
                pid = pids.get(ch)
                if pid is not None:
                    keys.append(pid)
                    cases.append(3)
        keys.append(EOS_ID)
        cases.append(3)
        enc_all.append((keys[: net.max_len], cases[: net.max_len], word_pos))

    for s in range(0, len(enc_all), batch_size):
        chunk = enc_all[s : s + batch_size]
        max_l = max(len(k) for k, _, _ in chunk)
        kk = torch.full((len(chunk), max_l), PAD_ID, dtype=torch.long)
        cc = torch.full((len(chunk), max_l), 3, dtype=torch.long)
        for i, (k, c, _) in enumerate(chunk):
            kk[i, : len(k)] = torch.tensor(k, dtype=torch.long)
            cc[i, : len(c)] = torch.tensor(c, dtype=torch.long)
        kk_d = kk.to(dev)
        cc_d = cc.to(dev)
        pos = torch.arange(max_l, device=dev).unsqueeze(0).expand(len(chunk), max_l)
        attn_mask = (kk_d != PAD_ID)[:, None, None, :].expand(len(chunk), 1, max_l, max_l)
        eye = torch.eye(max_l, dtype=torch.bool, device=dev).view(1, 1, max_l, max_l)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
            logits = net(kk_d, cc_d, pos=pos, attn_mask=attn_mask | eye)
        lp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
        for i, (k, _, wpos) in enumerate(chunk):
            row: list[dict[str, float] | None] = []
            for p in wpos:
                if p is None or p >= len(k):
                    row.append(None)
                    continue
                kid = k[p]
                if kid < alpha_min:
                    row.append(None)
                    continue
                forms_list = rows[kid]
                row.append({f: float(lp[i, p, j]) for j, f in enumerate(forms_list)})
            out.append(row)
    return out


def beam_hypotheses(
    r: Restorer,
    text: str,
    em_gen: list[dict[str, float] | None],
    em_sources: list[list[dict[str, float] | None]],
    beam_size: int = 32,
    k_max: int = 16,
    cap: int = 20,
    oov_pen: float = -15.0,
    lam: float = 1.0,
) -> list[tuple[str, list[float], float]]:
    """Return list of (restored_text, [tag_ll_per_src...], ng_ll) sorted by beam score desc."""
    n_src = len(em_sources)
    if not text.strip():
        return [(text, [0.0] * n_src, 0.0)]
    matches = list(re.finditer(r"\S+", text))
    tokens = [m.group() for m in matches]
    cols, affixes = make_union_cols(r, tokens, em_gen, k_max=k_max, cap=cap)
    active_idx = [i for i, c in enumerate(cols) if c != [""]]
    sub_cols = [cols[i] for i in active_idx]
    m_len = len(sub_cols)

    def sc_from(em_src, oi: int, f: str) -> float:
        if em_src is not None and oi < len(em_src) and em_src[oi] is not None:
            return em_src[oi].get(f, oov_pen)
        return 0.0

    def rebuild(sub_words: list[str]) -> str:
        chosen = [""] * len(cols)
        for oi, w in zip(active_idx, sub_words):
            chosen[oi] = w
        out: list[str] = []
        end = 0
        for m_obj, word, (lead, trail) in zip(matches, chosen, affixes):
            out.append(text[end : m_obj.start()])
            out.append(r._reapply_case(m_obj.group(), lead + word + trail))
            end = m_obj.end()
        out.append(text[end:])
        return "".join(out)

    if m_len == 0:
        return [(rebuild([]), [0.0] * n_src, 0.0)]

    if m_len == 1:
        oi = active_idx[0]
        uni_denom = r._uni_denom
        hyps = []
        for f in sub_cols[0]:
            tg = sc_from(em_gen, oi, f)
            ts = [sc_from(es, oi, f) for es in em_sources]
            n_ll = math.log((r._uni.get(f, 0) + 1) / uni_denom)
            hyps.append((n_ll + lam * tg, ts, n_ll, [f]))
        hyps.sort(key=lambda x: -x[0])
        return [(rebuild(w), ts, n) for _, ts, n, w in hyps[:beam_size]]

    EG = [[sc_from(em_gen, active_idx[ai], f) for f in col] for ai, col in enumerate(sub_cols)]
    ES = [
        [[sc_from(es, active_idx[ai], f) for f in col] for ai, col in enumerate(sub_cols)]
        for es in em_sources
    ]
    first = [r._transition_row(sub_cols[0], c, True) for c in sub_cols[1]]
    beam: list[tuple[float, list[float], float, list[int]]] = []
    for j in range(len(sub_cols[1])):
        for k in range(len(sub_cols[0])):
            tg = EG[0][k] + EG[1][j]
            ts = [e_arr[0][k] + e_arr[1][j] for e_arr in ES]
            n_ll = first[j][k]
            beam.append((n_ll + lam * tg, ts, n_ll, [k, j]))
    beam = heapq.nlargest(beam_size, beam, key=lambda x: x[0])

    if m_len > 2:
        cb = _case_bonuses_for_active(r, tokens, cols, active_idx)
        tri_get = r._tri.get
        unk = r._unk
        for ai in range(2, m_len):
            cur_col = sub_cols[ai]
            bi = [r._transition_row(sub_cols[ai - 1], c, False) for c in cur_col]
            cb_i = cb[ai]
            nxt: list[tuple[float, list[float], float, list[int]]] = []
            for sc_prev, ts_prev, n_prev, path in beam:
                k, j = path[-2], path[-1]
                ctx = sub_cols[ai - 2][k] + " " + sub_cols[ai - 1][j]
                n_ctx = tri_get(ctx, 0)
                for m_idx, c in enumerate(cur_col):
                    p2 = bi[m_idx][j]
                    if n_ctx and p2 != unk:
                        p2 = r._blend(p2, ctx + " " + c, n_ctx)
                    c_bon = cb_i[m_idx][j] if cb_i is not None else 0.0
                    dg = EG[ai][m_idx]
                    ts_new = [ts_prev[si] + ES[si][ai][m_idx] for si in range(n_src)]
                    dn = p2 + c_bon
                    nxt.append((sc_prev + dn + lam * dg, ts_new, n_prev + dn, path + [m_idx]))
            beam = heapq.nlargest(beam_size, nxt, key=lambda x: x[0])

    return [
        (rebuild([sub_cols[ai][idx] for ai, idx in enumerate(path)]), ts, n)
        for _, ts, n, path in beam
    ]


def load_lm(
    ckpt_path: str, vocab_path: str, dev: torch.device
) -> tuple[AccentedLM, LMTokenizer, bool, str, int]:
    tok = LMTokenizer(vocab_path)
    cfg_path = ckpt_path + ".json"
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8")) if Path(cfg_path).exists() else {}
    reverse = bool(cfg.get("reverse", False))
    d = int(cfg.get("d", 512))
    layers = int(cfg.get("layers", 8))
    heads = int(cfg.get("heads", 8))
    d_ff = int(cfg.get("d_ff", 1536))
    max_len = int(cfg.get("max_len", 256))
    lm = AccentedLM(
        vocab_size=tok.vocab_size,
        d=d,
        layers=layers,
        heads=heads,
        d_ff=d_ff,
        max_len=max_len,
        dropout=0.0,
    ).to(dev)
    sd = torch.load(ckpt_path, map_location=dev)
    lm.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
    lm.eval()
    return lm, tok, reverse, Path(ckpt_path).stem, d


@torch.no_grad()
def score_lm_features(
    lm: AccentedLM,
    tok: LMTokenizer,
    reverse: bool,
    all_hyps: list[list[tuple[str, list[float], float]]],
    dev: torch.device,
    batch_size: int = 64,
    margin_thresh: float | None = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], int]:
    flat_texts: list[str] = []
    sent_slices: list[tuple[int, int] | None] = []
    scored_sents = 0
    for hyps in all_hyps:
        skip = len(hyps) == 1
        if not skip and margin_thresh is not None:
            m = (sum(hyps[0][1]) / max(len(hyps[0][1]), 1) + hyps[0][2]) - (
                sum(hyps[1][1]) / max(len(hyps[1][1]), 1) + hyps[1][2]
            )
            if m > margin_thresh:
                skip = True
        if skip:
            sent_slices.append(None)
            continue
        scored_sents += 1
        st = len(flat_texts)
        for h in hyps:
            flat_texts.append(h[0])
        sent_slices.append((st, len(flat_texts)))

    flat_tok = np.zeros(len(flat_texts), dtype=np.float64)
    flat_case = np.zeros(len(flat_texts), dtype=np.float64)
    encoded = [tok.encode(t, add_bos_eos=True) for t in flat_texts]
    if reverse:
        encoded = [(t[::-1], c[::-1]) for t, c in encoded]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]))
    for s in range(0, len(order), batch_size):
        idxs = order[s : s + batch_size]
        max_l = min(max(len(encoded[i][0]) for i in idxs), lm.max_len)
        tk = torch.full((len(idxs), max_l), PAD_ID, dtype=torch.long)
        cs = torch.full((len(idxs), max_l), 3, dtype=torch.long)
        for bi, orig_i in enumerate(idxs):
            t_ids, c_ids = encoded[orig_i]
            m = min(len(t_ids), max_l)
            tk[bi, :m] = torch.tensor(t_ids[:m], dtype=torch.long)
            cs[bi, :m] = torch.tensor(c_ids[:m], dtype=torch.long)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
            ll_t, ll_c = lm.score_sequences(tk.to(dev), cs.to(dev))
        lt_np = ll_t.cpu().numpy()
        lc_np = ll_c.cpu().numpy()
        for bi, orig_i in enumerate(idxs):
            flat_tok[orig_i] = float(lt_np[bi])
            flat_case[orig_i] = float(lc_np[bi])

    out = []
    for hyps, sl in zip(all_hyps, sent_slices):
        if sl is None:
            out.append((np.zeros(len(hyps)), np.zeros(len(hyps))))
        else:
            st, en = sl
            out.append((flat_tok[st:en], flat_case[st:en]))
    return out, scored_sents


def build_feature_matrices(
    all_hyps: list[list[tuple[str, list[float], float]]],
    tag_names: list[str],
    lm_feats_list: list[list[tuple[np.ndarray, np.ndarray]]],
    lm_names: list[str],
) -> tuple[list[np.ndarray], list[str]]:
    names = list(tag_names) + ["ng"]
    for i in range(len(lm_feats_list)):
        names += [f"lm{i}_tok", f"lm{i}_case"]
    mats = []
    n_tag = len(tag_names)
    for si, hyps in enumerate(all_hyps):
        cols = [np.array([h[1][ti] for h in hyps], dtype=np.float64) for ti in range(n_tag)]
        cols.append(np.array([h[2] for h in hyps], dtype=np.float64))
        for lf in lm_feats_list:
            lt, lc = lf[si]
            cols.append(lt)
            cols.append(lc)
        mats.append(np.stack(cols, axis=1))
    return mats, names


def score_subset(
    gold: list[str],
    all_hyps,
    mats: list[np.ndarray],
    w: np.ndarray,
    indices: list[int],
    max_b: int | None = None,
):
    g_sub = [gold[i] for i in indices]
    preds = []
    for i in indices:
        mat = mats[i][:max_b] if max_b is not None else mats[i]
        best_j = int(np.argmax(mat @ w))
        preds.append(all_hyps[i][best_j][0])
    return score(g_sub, preds), preds


def _hyp_token_matches(gold: list[str], all_hyps) -> list[np.ndarray]:
    """Per sentence: array [B] of correct token counts."""
    out = []
    for g_s, hyps in zip(gold, all_hyps):
        gw = [t.lower() for t in g_s.split()]
        arr = np.array(
            [sum(a == b.lower() for a, b in zip(gw, h[0].split())) for h in hyps], dtype=np.float64
        )
        out.append(arr)
    return out


def fit_weights_smooth_adam(
    gold: list[str],
    all_hyps,
    tok_matches: list[np.ndarray],
    mats: list[np.ndarray],
    indices: list[int],
    active_mask: np.ndarray,
    steps: int = 250,
    lr: float = 0.08,
    l2: float = 1e-3,
) -> tuple[np.ndarray, float]:
    """Optimize expected token accuracy under softmax(mat @ w) with non-negativity + L2,
    then run fine coordinate polish on exact token accuracy."""
    F = len(active_mask)
    w = np.zeros(F, dtype=np.float64)
    w[active_mask] = 0.5
    m_adam = np.zeros(F, dtype=np.float64)
    v_adam = np.zeros(F, dtype=np.float64)
    best_w = w.copy()
    best_acc = score_subset(gold, all_hyps, mats, w, indices)[0].accuracy
    n_idx = float(len(indices))

    for t in range(1, steps + 1):
        grad = np.zeros(F, dtype=np.float64)
        for i in indices:
            X = mats[i]
            r = tok_matches[i]
            s = X @ w
            s = s - s.max()
            p = np.exp(s)
            p /= p.sum()
            # Maximize E[r] -> minimize -E[r]; d(-E[r])/dw = -X^T (p * (r - E[r]))
            er = float(p @ r)
            grad -= X.T @ (p * (r - er))
        grad = (grad / n_idx) + l2 * w
        grad *= active_mask
        m_adam = 0.9 * m_adam + 0.1 * grad
        v_adam = 0.999 * v_adam + 0.001 * (grad * grad)
        mh = m_adam / (1.0 - 0.9**t)
        vh = v_adam / (1.0 - 0.999**t)
        w = np.maximum(0.0, w - lr * mh / (np.sqrt(vh) + 1e-8)) * active_mask
        if t % 25 == 0 or t == steps:
            acc = score_subset(gold, all_hyps, mats, w, indices)[0].accuracy
            if acc > best_acc + 1e-12:
                best_acc = acc
                best_w = w.copy()

    # Fine coordinate polish on exact accuracy
    w = best_w.copy()
    for step in (0.25, 0.1, 0.05):
        improved = True
        while improved:
            improved = False
            for fi in range(F):
                if not active_mask[fi]:
                    continue
                for d in (-step, step):
                    cand_v = max(0.0, round(w[fi] + d, 3))
                    if cand_v == w[fi]:
                        continue
                    w_try = w.copy()
                    w_try[fi] = cand_v
                    acc = score_subset(gold, all_hyps, mats, w_try, indices)[0].accuracy
                    if acc > best_acc + 1e-12:
                        best_acc = acc
                        w = w_try
                        improved = True
    return w, best_acc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lms", default="")
    ap.add_argument("--lm-vocab", default=".tmp/neural/lm/lm_vocab.json")
    ap.add_argument("--tagger", default="", help="Optional legacy big_final.pt:512:8")
    ap.add_argument("--tagger-vocab", default=".tmp/neural/vocab.json")
    ap.add_argument("--taggers-v2", default="", help="Comma-separated TaggerV2 checkpoints")
    ap.add_argument("--mode", choices=("tune", "eval"), default="tune")
    ap.add_argument("--sets", default="ext-tune,dev,test,external,nrl")
    ap.add_argument("--beam", type=int, default=32)
    ap.add_argument("--weights", default="")
    ap.add_argument("--margin-thresh", type=float, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dev = torch.device(
        args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu"
    )
    m = Model.load(os.environ.get("VD_DATA"))
    r = m._restorer
    tv2_paths = [p for p in args.taggers_v2.split(",") if p]
    lm_paths = [p for p in args.lms.split(",") if p]
    lm_names = [Path(p).stem for p in lm_paths]
    sets_all = load_eval_sets()

    def run_taggers(
        S: list[str],
    ) -> tuple[
        list[str],
        list[list[dict[str, float] | None]],
        list[dict[str, float] | None],
        dict[str, float],
    ]:
        tag_names: list[str] = []
        em_sources: list[list[dict[str, float] | None]] = []
        v2_ems: list[list[dict[str, float] | None]] = []
        times: dict[str, float] = {}
        if args.tagger:
            t0 = time.time()
            net1, V1, _, kid1 = load_tagger(args.tagger, args.tagger_vocab, dev)
            em1 = compute_emissions(net1, V1, kid1, S, dev, temp=1.0, skip_punct_only=True)
            del net1
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            tag_names.append("tag1")
            em_sources.append(em1)
            times["tag1"] = time.time() - t0
        for idx, p in enumerate(tv2_paths):
            t0 = time.time()
            net2, tbl2, tok2 = load_tagger_v2(p, args.lm_vocab, dev)
            em2 = compute_emissions_v2(net2, tbl2, tok2, S, dev, batch_size=64)
            del net2
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            nm = Path(p).stem
            tag_names.append(nm)
            em_sources.append(em2)
            v2_ems.append(em2)
            times[nm] = time.time() - t0
        if v2_ems:
            em_gen = v2_ems[0] if len(v2_ems) == 1 else average_emissions(v2_ems)
        else:
            em_gen = em_sources[0]
        return tag_names, em_sources, em_gen, times

    if args.mode == "tune":
        regs = sets_all["ext-tune"]
        G = [g for v in regs.values() for g in v]
        S = [strip_accent_keep_case(g) for g in G]
        tag_names, em_sources, em_gen, t_times = run_taggers(S)

        def greedy_acc(em_list):
            ps = []
            for s_txt, e_row in zip(S, em_list):
                out_t = []
                for i, tk in enumerate(s_txt.split()):
                    ld, _cr, tr = Restorer._split_punct(tk)
                    if i < len(e_row) and e_row[i]:
                        bf = max(e_row[i], key=e_row[i].get)
                        out_t.append(Restorer._reapply_case(tk, ld + bf + tr))
                    else:
                        out_t.append(tk)
                ps.append(" ".join(out_t))
            return score(G, ps).accuracy

        print(
            "Tagger greedy ext-tune: "
            + "  ".join(f"{nm}={greedy_acc(es):.4%}" for nm, es in zip(tag_names, em_sources))
            + f"  gen={greedy_acc(em_gen):.4%}",
            flush=True,
        )

        t_b0 = time.time()
        all_hyps = [
            beam_hypotheses(r, s, eg, [es[si] for es in em_sources], beam_size=args.beam)
            for si, (s, eg) in enumerate(zip(S, em_gen))
        ]
        t_beam = time.time() - t_b0

        tok_matches = _hyp_token_matches(G, all_hyps)
        tot_tok = sum(len(g_s.split()) for g_s in G)
        for b in (16, 32, 64):
            if b <= args.beam:
                ok_b = sum(int(tm[:b].max()) for tm in tok_matches)
                print(
                    f"Beam B={b:2d} oracle on ext-tune: {ok_b / tot_tok:.4%} (errs={tot_tok - ok_b})",
                    flush=True,
                )

        lm_feats_list = []
        lm_times = []
        for lp_path in lm_paths:
            lm, tok, rev, name, d = load_lm(lp_path, args.lm_vocab, dev)
            bs = 32 if d >= 768 else 64
            tl = time.time()
            lf, _ = score_lm_features(lm, tok, rev, all_hyps, dev, batch_size=bs)
            lm_times.append((name, time.time() - tl))
            lm_feats_list.append(lf)
            del lm
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        mats, names = build_feature_matrices(all_hyps, tag_names, lm_feats_list, lm_names)
        print(
            f"Timings ({len(S)} sents, {dev}): "
            + ", ".join(f"{k}={v * 1000 / len(S):.2f}ms/s" for k, v in t_times.items())
            + f", beam={t_beam * 1000 / len(S):.2f}ms/s, "
            + ", ".join(f"{nm}={dt * 1000 / len(S):.2f}ms/s" for nm, dt in lm_times),
            flush=True,
        )
        all_idx = list(range(len(S)))
        rng = np.random.default_rng(42)
        folds = np.array_split(rng.permutation(len(S)), 5)

        def run_ablation(label: str, feat_subset: list[str]):
            mask = np.array([nm in feat_subset for nm in names], dtype=bool)
            w_fit, acc_fit = fit_weights_smooth_adam(G, all_hyps, tok_matches, mats, all_idx, mask)
            cv_ok = cv_tot = 0
            for fi in range(5):
                va = folds[fi].tolist()
                tr = np.concatenate([folds[j] for j in range(5) if j != fi]).tolist()
                wf, _ = fit_weights_smooth_adam(G, all_hyps, tok_matches, mats, tr, mask, steps=150)
                sc_v, _ = score_subset(G, all_hyps, mats, wf, va)
                cv_ok += sc_v.correct
                cv_tot += sc_v.total
            w_str = ", ".join(
                f"{nm}={val:.2f}" for nm, val in zip(names, w_fit) if mask[names.index(nm)]
            )
            print(
                f"  {label:32s} | full={acc_fit:.4%} ({round((1 - acc_fit) * tot_tok):4d}) | 5-fold-CV={cv_ok / cv_tot:.4%} ({cv_tot - cv_ok:4d}) | [{w_str}]",
                flush=True,
            )
            return w_fit, cv_ok / cv_tot

        print(
            "\n=== Ablations on ext-tune (smooth expected-acc Adam + coord polish) ===", flush=True
        )
        base_f = list(tag_names) + ["ng"]
        best_w, best_cv = run_ablation("taggers+ng (no LM)", base_f)
        best_label = "taggers+ng (no LM)"
        active_f = list(base_f)
        for i, nm in enumerate(lm_names):
            active_f += [f"lm{i}_tok", f"lm{i}_case"]
            w_cur, cv_cur = run_ablation("+ " + nm, active_f)
            if cv_cur >= best_cv:
                best_cv = cv_cur
                best_w = w_cur
                best_label = "+ " + nm

        print(f"\nBEST CV ({best_label}): {best_cv:.4%}")
        print(f"LOCKED --weights {','.join(f'{x:.3f}' for x in best_w)}", flush=True)
        for b in (16, 32, 64):
            if b <= args.beam:
                sc_b, _ = score_subset(G, all_hyps, mats, best_w, all_idx, max_b=b)
                print(
                    f"  B={b:2d}: {sc_b.accuracy:.4%} (errs={sc_b.total - sc_b.correct})",
                    flush=True,
                )
        return 0

    # Eval mode
    w_vec = np.array([float(x) for x in args.weights.split(",")], dtype=np.float64)
    for name in args.sets.split(","):
        regs = sets_all[name]
        G = [g for v in regs.values() for g in v]
        S = [strip_accent_keep_case(g) for g in G]
        t0 = time.time()
        tag_names, em_sources, em_gen, _ = run_taggers(S)
        all_hyps = [
            beam_hypotheses(r, s, eg, [es[si] for es in em_sources], beam_size=args.beam)
            for si, (s, eg) in enumerate(zip(S, em_gen))
        ]
        lm_feats_list = []
        for lp_path in lm_paths:
            lm, tok, rev, _, d = load_lm(lp_path, args.lm_vocab, dev)
            bs = 32 if d >= 768 else 64
            lf, _ = score_lm_features(
                lm, tok, rev, all_hyps, dev, batch_size=bs, margin_thresh=args.margin_thresh
            )
            lm_feats_list.append(lf)
            del lm
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        mats, names = build_feature_matrices(all_hyps, tag_names, lm_feats_list, lm_names)
        assert len(w_vec) == len(names), (
            f"Expected {len(names)} weights ({names}), got {len(w_vec)}"
        )
        sc, preds = score_subset(G, all_hyps, mats, w_vec, list(range(len(S))))
        el = time.time() - t0
        per = []
        off = 0
        for reg, v in regs.items():
            s2 = score(v, preds[off : off + len(v)])
            per.append(f"{reg[:16]} {s2.accuracy:.2%} ({s2.total - s2.correct})")
            off += len(v)
        print(
            f"{name:10s} | {sc.accuracy:.4%} ({sc.correct}/{sc.total}, errs={sc.total - sc.correct}, skip={sc.skipped}) "
            f"[{el * 1000 / len(S):.1f}ms/s] | [{'; '.join(per)}]",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
