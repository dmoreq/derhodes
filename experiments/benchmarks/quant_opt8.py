"""Option 8a-Lite quantization benchmark: S3 (GPU W8A16 / W4A16-Hybrid / W4A16-Full) & S4 (CPU ONNX INT8).

Runs 100% remotely on Colab VMs. Zero tracked repo edits.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

VN_ROOT = os.environ.get("VN_ROOT", "/content/repo")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neural"))
sys.path.insert(0, VN_ROOT)

from bench_opt8_lite import (
    W_OPT8_DEFAULT,
    beam_hypotheses_gated,
    compute_emissions_fast,
    cuda_mem_mb,
    greedy_from_em,
    load_lm_dtype,
    load_tagger_v2_dtype,
    proc_mem_mb,
)
from eval_v2 import load_eval_sets
from lm_tok import BOS_ID, EOS_ID, PAD_ID, LMTokenizer
from rescore import build_feature_matrices, score_subset

from vndiacritics.eval import score
from vndiacritics.model import Model
from vndiacritics.normalize import nfc, strip_accent, strip_accent_keep_case, to_old_tone_style
from vndiacritics.restore import Restorer


class QuantLinear(nn.Module):
    """Per-channel INT8 or group-128 packed INT4 weight-only linear layer (dequant on forward)."""

    def __init__(self, mod: nn.Linear, bits: int = 8, group_size: int = 128) -> None:
        super().__init__()
        self.in_features = mod.in_features
        self.out_features = mod.out_features
        self.bits = bits
        self.group_size = group_size
        w = mod.weight.detach().float()
        if bits == 8:
            scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 127.0
            q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
            self.register_buffer("qweight", q)
            self.register_buffer("scale", scale.to(torch.float16))
        elif bits == 4:
            # Pad in_features to multiple of group_size
            pad = (group_size - (self.in_features % group_size)) % group_size
            if pad:
                w = F.pad(w, (0, pad))
            O, I_pad = w.shape
            wg = w.view(O, I_pad // group_size, group_size)
            scale = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-6) / 7.0
            q = (torch.round(wg / scale).clamp(-8, 7) + 8).to(torch.uint8)  # 0..15
            # Pack 2 int4 into 1 uint8
            q_flat = q.view(O, I_pad)
            packed = (q_flat[:, 0::2] << 4) | q_flat[:, 1::2]
            self.register_buffer("qweight", packed)
            self.register_buffer("scale", scale.squeeze(-1).to(torch.float16))
            self._i_pad = I_pad
        else:
            raise ValueError(f"Unsupported bits={bits}")
        if mod.bias is not None:
            self.register_buffer("bias", mod.bias.detach().to(torch.float16))
        else:
            self.bias = None

    def _dequant(self, dtype: torch.dtype) -> torch.Tensor:
        if self.bits == 8:
            return self.qweight.to(dtype) * self.scale.to(dtype)
        p = self.qweight
        hi = (p >> 4).to(torch.int8) - 8
        lo = (p & 0x0F).to(torch.int8) - 8
        q = torch.stack([hi, lo], dim=-1).view(
            self.out_features, self._i_pad // self.group_size, self.group_size
        )
        w = (q.to(dtype) * self.scale.to(dtype).unsqueeze(-1)).view(self.out_features, self._i_pad)
        return w[:, : self.in_features]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(
            x, self._dequant(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None
        )


class QuantEmbedding(nn.Module):
    """Per-row INT8 or group-128 packed INT4 embedding table."""

    def __init__(self, mod: nn.Embedding, bits: int = 8, group_size: int = 128) -> None:
        super().__init__()
        self.num_embeddings = mod.num_embeddings
        self.embedding_dim = mod.embedding_dim
        self.bits = bits
        self.group_size = group_size
        w = mod.weight.detach().float()
        if bits == 8:
            scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 127.0
            q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
            self.register_buffer("qweight", q)
            self.register_buffer("scale", scale.to(torch.float16))
        elif bits == 4:
            pad = (group_size - (self.embedding_dim % group_size)) % group_size
            if pad:
                w = F.pad(w, (0, pad))
            N, D_pad = w.shape
            wg = w.view(N, D_pad // group_size, group_size)
            scale = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-6) / 7.0
            q = (torch.round(wg / scale).clamp(-8, 7) + 8).to(torch.uint8)
            q_flat = q.view(N, D_pad)
            packed = (q_flat[:, 0::2] << 4) | q_flat[:, 1::2]
            self.register_buffer("qweight", packed)
            self.register_buffer("scale", scale.squeeze(-1).to(torch.float16))
            self._d_pad = D_pad
        else:
            raise ValueError(f"Unsupported bits={bits}")

    def _dequant_rows(self, idx: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if self.bits == 8:
            return self.qweight[idx].to(dtype) * self.scale[idx].to(dtype)
        p = self.qweight[idx]
        hi = (p >> 4).to(torch.int8) - 8
        lo = (p & 0x0F).to(torch.int8) - 8
        q = torch.stack([hi, lo], dim=-1).view(
            *idx.shape, self._d_pad // self.group_size, self.group_size
        )
        w = (q.to(dtype) * self.scale[idx].to(dtype).unsqueeze(-1)).view(*idx.shape, self._d_pad)
        return w[..., : self.embedding_dim]

    def full_weight(self, dtype: torch.dtype) -> torch.Tensor:
        if self.bits == 8:
            return self.qweight.to(dtype) * self.scale.to(dtype)
        p = self.qweight
        hi = (p >> 4).to(torch.int8) - 8
        lo = (p & 0x0F).to(torch.int8) - 8
        q = torch.stack([hi, lo], dim=-1).view(
            self.num_embeddings, self._d_pad // self.group_size, self.group_size
        )
        w = (q.to(dtype) * self.scale.to(dtype).unsqueeze(-1)).view(
            self.num_embeddings, self._d_pad
        )
        return w[:, : self.embedding_dim]

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self._dequant_rows(idx, torch.float16)


def quantize_module_inplace(model: nn.Module, linear_bits: int, emb_bits: int) -> None:
    """Replace nn.Linear and large nn.Embedding layers with QuantLinear / QuantEmbedding."""
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Linear) and child.in_features * child.out_features >= 16384:
            setattr(model, name, QuantLinear(child, bits=linear_bits))
        elif (
            isinstance(child, nn.Embedding) and child.num_embeddings * child.embedding_dim >= 100000
        ):
            setattr(model, name, QuantEmbedding(child, bits=emb_bits))
        else:
            quantize_module_inplace(child, linear_bits, emb_bits)


def module_bytes_mb(model: nn.Module) -> float:
    tot = 0
    for p in model.parameters():
        tot += p.numel() * p.element_size()
    for b in model.buffers():
        tot += b.numel() * b.element_size()
    return tot / (1024.0**2)


@torch.no_grad()
def score_quant_lm(
    lm,
    toks: torch.Tensor,
    cases: torch.Tensor,
    pad_id: int = 0,
    alpha_min_id: int = 24,
    chunk_rows: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    h = lm.hidden(toks[:, :-1], cases[:, :-1])
    tgt_t = toks[:, 1:]
    tgt_c = cases[:, 1:]
    B, Tm1, D = h.shape
    h_flat = h.reshape(-1, D)
    tgt_flat = tgt_t.reshape(-1)
    n_rows = h_flat.shape[0]
    if isinstance(lm.tok_emb, QuantEmbedding):
        w_emb = lm.tok_emb.full_weight(h.dtype)
    else:
        w_emb = lm.tok_emb.weight
    nll_tok = torch.empty(n_rows, dtype=torch.float32, device=h.device)
    for st in range(0, n_rows, chunk_rows):
        en = min(st + chunk_rows, n_rows)
        logits_c = F.linear(h_flat[st:en], w_emb)
        nll_tok[st:en] = F.cross_entropy(
            logits_c.float(), tgt_flat[st:en], ignore_index=pad_id, reduction="none"
        )
    nll_tok = nll_tok.view(B, Tm1)
    ll_tok = (-nll_tok * (tgt_t != pad_id)).sum(dim=1)
    tgt_tok_emb = lm.tok_emb(tgt_t)
    logits_case = lm.case_head(F.silu(lm.case_proj(h) + lm.tok_case_proj(tgt_tok_emb)))
    nll_case = F.cross_entropy(
        logits_case.float().reshape(-1, 4), tgt_c.reshape(-1), reduction="none"
    ).view(B, Tm1)
    case_mask = (tgt_t >= alpha_min_id) & (tgt_c < 3)
    ll_case = (-nll_case * case_mask).sum(dim=1)
    return ll_tok, ll_case


@torch.no_grad()
def score_quant_lm_features(
    lm, tok: LMTokenizer, reverse: bool, all_hyps, dev: torch.device, batch_size: int = 64
):
    flat_texts, sent_slices = [], []
    for hyps in all_hyps:
        if len(hyps) <= 1:
            sent_slices.append(None)
            continue
        st = len(flat_texts)
        for h in hyps:
            flat_texts.append(h[0])
        sent_slices.append((st, len(flat_texts)))
    flat_tok = np.zeros(len(flat_texts), dtype=np.float64)
    flat_case = np.zeros(len(flat_texts), dtype=np.float64)
    if flat_texts:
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
            ll_t, ll_c = score_quant_lm(lm, tk.to(dev), cs.to(dev))
            lt_np, lc_np = ll_t.cpu().numpy(), ll_c.cpu().numpy()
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
    return out


def run_gpu_quant(args) -> int:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sets_all = load_eval_sets()
    G = [g for v in sets_all["ext-tune"].values() for g in v]
    S = [strip_accent_keep_case(g) for g in G]
    m = Model.load(args.vd_data)
    r = m._restorer

    modes = [
        ("fp16", 16, 16),
        ("w8a16", 8, 8),
        ("w4a16_hybrid", 4, 8),
        ("w4a16_full", 4, 4),
    ]
    out_data = {"task": "gpu-quant", "device": str(dev), "results": {}}
    print(f"=== S3: GPU Weight-Only Quantization on ext-tune ({dev}) ===", flush=True)
    for label, lb, eb in modes:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
        n_tv2, tbl_tv2, tok_tv2 = load_tagger_v2_dtype(args.tv2, args.lm_vocab, dev, torch.float16)
        n_l2r, tok_l2r, rev_l2r, _, _ = load_lm_dtype(args.l2r, args.lm_vocab, dev, torch.float16)
        n_r2l, tok_r2l, rev_r2l, _, _ = load_lm_dtype(args.r2l, args.lm_vocab, dev, torch.float16)
        if lb < 16 or eb < 16:
            quantize_module_inplace(n_tv2, lb, eb)
            quantize_module_inplace(n_l2r, lb, eb)
            quantize_module_inplace(n_r2l, lb, eb)
            n_tv2.to(dev)
            n_l2r.to(dev)
            n_r2l.to(dev)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        size_mb = module_bytes_mb(n_tv2) + module_bytes_mb(n_l2r) + module_bytes_mb(n_r2l)
        va_stat, _, _ = cuda_mem_mb(dev)

        # Warmup
        _ = compute_emissions_fast(n_tv2, tbl_tv2, tok_tv2, S[:16], dev, batch_size=16)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        em2 = compute_emissions_fast(n_tv2, tbl_tv2, tok_tv2, S, dev, batch_size=64)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_em2 = (time.perf_counter() - t0) * 1000.0 / len(S)
        sc_g = score(G, greedy_from_em(S, em2))

        for tau_lbl, tau in [("B16_full", None), ("B16_tau5", 5.0), ("B8_tau5", 5.0)]:
            b = 8 if tau_lbl.startswith("B8") else 16
            t0 = time.perf_counter()
            all_hyps = []
            fast_cnt = 0
            for s, e2 in zip(S, em2):
                h, is_f = beam_hypotheses_gated(r, s, e2, beam_size=b, margin_tau=tau)
                all_hyps.append(h)
                if is_f:
                    fast_cnt += 1
            t_bm = (time.perf_counter() - t0) * 1000.0 / len(S)

            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            lf1 = score_quant_lm_features(n_l2r, tok_l2r, rev_l2r, all_hyps, dev, batch_size=64)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_l2r = (time.perf_counter() - t0) * 1000.0 / len(S)

            t0 = time.perf_counter()
            lf2 = score_quant_lm_features(n_r2l, tok_r2l, rev_r2l, all_hyps, dev, batch_size=64)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_r2l = (time.perf_counter() - t0) * 1000.0 / len(S)

            mats, _ = build_feature_matrices(all_hyps, ["tv2"], [lf1, lf2], ["l2r", "r2l"])
            sc, _ = score_subset(G, all_hyps, mats, W_OPT8_DEFAULT, list(range(len(S))))
            _, vp, _ = cuda_mem_mb(dev)
            rec = {
                "size_mb": round(size_mb, 1),
                "tv2_greedy_acc": round(sc_g.accuracy * 100.0, 4),
                "acc": round(sc.accuracy * 100.0, 4),
                "errs": sc.total - sc.correct,
                "skipped": sc.skipped,
                "fast_pct": round(100.0 * fast_cnt / len(S), 2),
                "t_em2_ms": round(t_em2, 3),
                "t_beam_ms": round(t_bm, 3),
                "t_l2r_ms": round(t_l2r, 3),
                "t_r2l_ms": round(t_r2l, 3),
                "t_total_ms": round(t_em2 + t_bm + t_l2r + t_r2l, 3),
                "vram_static_mb": round(va_stat, 1),
                "vram_peak_mb": round(vp, 1),
            }
            key = f"{label}_{tau_lbl}"
            out_data["results"][key] = rec
            print(
                f"  {key:22s} | sz={size_mb:5.1f}MB | tv2={rec['tv2_greedy_acc']:.2f}% | acc={rec['acc']:.4f}% ({rec['errs']:3d} err) "
                f"| ms={rec['t_total_ms']:5.2f} | vram_stat={va_stat:5.1f}MB peak={vp:5.1f}MB",
                flush=True,
            )
        del n_tv2, n_l2r, n_r2l
    Path(args.out).write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"Saved {args.out}", flush=True)
    return 0


def _ensure_onnx() -> None:
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError:
        print("Installing onnx onnxruntime onnxscript...", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime", "onnxscript"]
        )


class _TaggerONNXWrap(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, keys: torch.Tensor, cases: torch.Tensor) -> torch.Tensor:
        return self.net(keys, cases)


class _LMONNXWrap(nn.Module):
    def __init__(self, lm):
        super().__init__()
        self.lm = lm

    def forward(self, toks: torch.Tensor, cases: torch.Tensor):
        h = self.lm.hidden(toks[:, :-1], cases[:, :-1])
        logits_tok = F.linear(h, self.lm.tok_emb.weight)
        tgt_emb = self.lm.tok_emb(toks[:, 1:])
        logits_case = self.lm.case_head(
            F.silu(self.lm.case_proj(h) + self.lm.tok_case_proj(tgt_emb))
        )
        return logits_tok, logits_case


def _encode_tv2_cpu(tbl: dict, tok: LMTokenizer, s: str, max_len: int = 256):
    split = Restorer._split_punct
    pids = tok.punct_ids
    key_to_kid = tbl["key_to_kid"]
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
    return keys[:max_len], cases[:max_len], wpos


def _ort_tv2_emissions(sess, tbl, tok, srcs: list[str]) -> list[list[dict[str, float] | None]]:
    rows = tbl["rows"]
    alpha_min = tbl["alpha_min_id"]
    out = []
    for s in srcs:
        k, c, wpos = _encode_tv2_cpu(tbl, tok, s)
        kk = np.array([k], dtype=np.int64)
        cc = np.array([c], dtype=np.int64)
        logits = sess.run(None, {"keys": kk, "cases": cc})[0][0]
        logits = logits - logits.max(axis=-1, keepdims=True)
        lp = logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))
        row = []
        for p in wpos:
            if p is None or p >= len(k) or k[p] < alpha_min:
                row.append(None)
            else:
                row.append({f: float(lp[p, j]) for j, f in enumerate(rows[k[p]])})
        out.append(row)
    return out


def _ort_lm_score(
    sess, tok: LMTokenizer, reverse: bool, hyps: list[str], alpha_min: int = 24
) -> tuple[np.ndarray, np.ndarray]:
    if not hyps:
        return np.zeros(0), np.zeros(0)
    encs = [tok.encode(h, add_bos_eos=True) for h in hyps]
    if reverse:
        encs = [(t[::-1], c[::-1]) for t, c in encs]
    max_l = min(max(len(t) for t, _ in encs), 256)
    tk = np.full((len(encs), max_l), PAD_ID, dtype=np.int64)
    cs = np.full((len(encs), max_l), 3, dtype=np.int64)
    for i, (t, c) in enumerate(encs):
        m = min(len(t), max_l)
        tk[i, :m] = t[:m]
        cs[i, :m] = c[:m]
    lt, lc = sess.run(None, {"toks": tk, "cases": cs})
    # Log-softmax in float32 via numpy
    tgt_t = tk[:, 1:]
    tgt_c = cs[:, 1:]
    lt = lt.astype(np.float32)
    lt_max = lt.max(axis=-1, keepdims=True)
    lt_lse = lt_max + np.log(np.exp(lt - lt_max).sum(axis=-1, keepdims=True))
    idx_b = np.arange(len(encs))[:, None]
    idx_t = np.arange(tgt_t.shape[1])[None, :]
    ll_t_pos = lt[idx_b, idx_t, tgt_t] - lt_lse[..., 0]
    ll_tok = (ll_t_pos * (tgt_t != PAD_ID)).sum(axis=1)

    lc = lc.astype(np.float32)
    lc_max = lc.max(axis=-1, keepdims=True)
    lc_lse = lc_max + np.log(np.exp(lc - lc_max).sum(axis=-1, keepdims=True))
    ll_c_pos = lc[idx_b, idx_t, tgt_c] - lc_lse[..., 0]
    cmask = (tgt_t >= alpha_min) & (tgt_c < 3)
    ll_case = (ll_c_pos * cmask).sum(axis=1)
    return ll_tok, ll_case


def run_cpu_onnx(args) -> int:
    _ensure_onnx()
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    dev = torch.device("cpu")
    onnx_dir = Path("/content/onnx_opt8")
    onnx_dir.mkdir(parents=True, exist_ok=True)
    sets_all = load_eval_sets()
    G_all = [g for v in sets_all["ext-tune"].values() for g in v]
    S_all = [strip_accent_keep_case(g) for g in G_all]
    n_sub = args.cpu_n
    G = G_all[:n_sub]
    S = S_all[:n_sub]

    out_data = {"task": "cpu-onnx", "n_eval": n_sub, "cpu_threads": os.cpu_count(), "results": {}}
    print(f"=== S4: CPU ONNX INT8 Benchmark (n={n_sub}, cpus={os.cpu_count()}) ===", flush=True)

    # Baseline v4 CPU timing on same VM
    m = Model.load(args.vd_data)
    r = m._restorer
    t0 = time.perf_counter()
    P_v4 = [m.restore(s) for s in S]
    t_v4 = (time.perf_counter() - t0) * 1000.0 / len(S)
    sc_v4 = score(G, P_v4)
    out_data["results"]["baseline_v4_cpu"] = {
        "acc": round(sc_v4.accuracy * 100.0, 4),
        "errs": sc_v4.total - sc_v4.correct,
        "skipped": sc_v4.skipped,
        "mean_ms": round(t_v4, 3),
    }
    print(f"  baseline_v4_cpu: acc={sc_v4.accuracy:.4%} ms={t_v4:.2f}/s", flush=True)

    # Export fp32 ONNX then dynamic INT8 quantize
    def export_and_quant(name: str, wrapper: nn.Module, dummy, in_names, out_names, dyn_axes):
        fp32_p = onnx_dir / f"{name}_fp32.onnx"
        int8_p = onnx_dir / f"{name}_int8.onnx"
        if not fp32_p.exists():
            torch.onnx.export(
                wrapper,
                dummy,
                str(fp32_p),
                input_names=in_names,
                output_names=out_names,
                dynamic_axes=dyn_axes,
                opset_version=17,
            )
        if not int8_p.exists():
            quantize_dynamic(str(fp32_p), str(int8_p), weight_type=QuantType.QInt8)
        sz_fp32 = fp32_p.stat().st_size / (1024.0**2)
        sz_int8 = int8_p.stat().st_size / (1024.0**2)
        return fp32_p, int8_p, sz_fp32, sz_int8

    net_tv2, tbl_tv2, tok_tv2 = load_tagger_v2_dtype(args.tv2, args.lm_vocab, dev, torch.float32)
    dummy_k = torch.randint(1, 100, (1, 12), dtype=torch.long)
    dummy_c = torch.zeros((1, 12), dtype=torch.long)
    _t_fp32, t_int8, sz_t32, sz_t8 = export_and_quant(
        "tv2",
        _TaggerONNXWrap(net_tv2),
        (dummy_k, dummy_c),
        ["keys", "cases"],
        ["logits"],
        {"keys": {0: "B", 1: "T"}, "cases": {0: "B", 1: "T"}, "logits": {0: "B", 1: "T"}},
    )
    del net_tv2

    lm_l2r, tok_l2r, rev_l2r, _, _ = load_lm_dtype(args.l2r, args.lm_vocab, dev, torch.float32)
    _l_fp32, l_int8, sz_l32, sz_l8 = export_and_quant(
        "lm_l2r",
        _LMONNXWrap(lm_l2r),
        (dummy_k, dummy_c),
        ["toks", "cases"],
        ["logits_tok", "logits_case"],
        {
            "toks": {0: "B", 1: "T"},
            "cases": {0: "B", 1: "T"},
            "logits_tok": {0: "B", 1: "T"},
            "logits_case": {0: "B", 1: "T"},
        },
    )
    del lm_l2r

    lm_r2l, tok_r2l, rev_r2l, _, _ = load_lm_dtype(args.r2l, args.lm_vocab, dev, torch.float32)
    _r_fp32, r_int8, sz_r32, sz_r8 = export_and_quant(
        "lm_r2l",
        _LMONNXWrap(lm_r2l),
        (dummy_k, dummy_c),
        ["toks", "cases"],
        ["logits_tok", "logits_case"],
        {
            "toks": {0: "B", 1: "T"},
            "cases": {0: "B", 1: "T"},
            "logits_tok": {0: "B", 1: "T"},
            "logits_case": {0: "B", 1: "T"},
        },
    )
    del lm_r2l

    out_data["onnx_sizes_mb"] = {
        "tv2_fp32": round(sz_t32, 1),
        "tv2_int8": round(sz_t8, 1),
        "l2r_fp32": round(sz_l32, 1),
        "l2r_int8": round(sz_l8, 1),
        "r2l_fp32": round(sz_r32, 1),
        "r2l_int8": round(sz_r8, 1),
        "opt8_total_int8": round(sz_t8 + sz_l8 + sz_r8, 1),
    }
    print(f"ONNX sizes (MB): {out_data['onnx_sizes_mb']}", flush=True)

    so = ort.SessionOptions()
    so.intra_op_num_threads = min(os.cpu_count() or 2, 4)
    sess_tv2 = ort.InferenceSession(str(t_int8), so, providers=["CPUExecutionProvider"])
    sess_l2r = ort.InferenceSession(str(l_int8), so, providers=["CPUExecutionProvider"])
    sess_r2l = ort.InferenceSession(str(r_int8), so, providers=["CPUExecutionProvider"])
    rss_ort, _hwm_ort = proc_mem_mb()
    out_data["rss_after_ort_int8_mb"] = round(rss_ort, 1)

    # Option 5 CPU INT8 (TaggerV2 greedy)
    lat_t = []
    em2_all = []
    for s in S:
        t0 = time.perf_counter()
        em = _ort_tv2_emissions(sess_tv2, tbl_tv2, tok_tv2, [s])[0]
        lat_t.append((time.perf_counter() - t0) * 1000.0)
        em2_all.append(em)
    sc5 = score(G, greedy_from_em(S, em2_all))
    arr5 = np.array(lat_t)
    out_data["results"]["opt5_tv2_onnx_int8_cpu"] = {
        "acc": round(sc5.accuracy * 100.0, 4),
        "errs": sc5.total - sc5.correct,
        "skipped": sc5.skipped,
        "mean_ms": round(float(arr5.mean()), 2),
        "p50_ms": round(float(np.percentile(arr5, 50)), 2),
        "p95_ms": round(float(np.percentile(arr5, 95)), 2),
        "size_mb": round(sz_t8, 1),
        "rss_mb": round(rss_ort, 1),
    }
    print(
        f"  opt5_tv2_onnx_int8_cpu: acc={sc5.accuracy:.4%} mean={arr5.mean():.2f}ms p50={np.percentile(arr5, 50):.2f}ms p95={np.percentile(arr5, 95):.2f}ms sz={sz_t8:.1f}MB",
        flush=True,
    )

    # Option 8a-Lite CPU INT8 (gated B=8, tau=5.0 and B=16, tau=4.0)
    for cfg_name, b, tau in [
        ("opt8_int8_B8_tau5", 8, 5.0),
        ("opt8_int8_B8_tau4", 8, 4.0),
        ("opt8_int8_B16_tau5", 16, 5.0),
    ]:
        preds = []
        lats = []
        fast_cnt = 0
        for i, s in enumerate(S):
            t0 = time.perf_counter()
            hyps, is_f = beam_hypotheses_gated(r, s, em2_all[i], beam_size=b, margin_tau=tau)
            if is_f:
                fast_cnt += 1
                preds.append(hyps[0][0])
            else:
                texts = [h[0] for h in hyps]
                lt1, lc1 = _ort_lm_score(sess_l2r, tok_l2r, rev_l2r, texts)
                lt2, lc2 = _ort_lm_score(sess_r2l, tok_r2l, rev_r2l, texts)
                col_tv2 = np.array([h[1][0] for h in hyps], dtype=np.float64)
                col_ng = np.array([h[2] for h in hyps], dtype=np.float64)
                mat = np.stack([col_tv2, col_ng, lt1, lc1, lt2, lc2], axis=1)
                preds.append(hyps[int(np.argmax(mat @ W_OPT8_DEFAULT))][0])
            lats.append(lat_t[i] + (time.perf_counter() - t0) * 1000.0)
        sc8 = score(G, preds)
        arr8 = np.array(lats)
        rss_c, hwm_c = proc_mem_mb()
        out_data["results"][cfg_name] = {
            "acc": round(sc8.accuracy * 100.0, 4),
            "errs": sc8.total - sc8.correct,
            "skipped": sc8.skipped,
            "fast_pct": round(100.0 * fast_cnt / len(S), 2),
            "mean_ms": round(float(arr8.mean()), 2),
            "p50_ms": round(float(np.percentile(arr8, 50)), 2),
            "p95_ms": round(float(np.percentile(arr8, 95)), 2),
            "rss_mb": round(rss_c, 1),
            "hwm_mb": round(hwm_c, 1),
        }
        print(
            f"  {cfg_name:20s}: acc={sc8.accuracy:.4%} fast={100.0 * fast_cnt / len(S):5.1f}% "
            f"mean={arr8.mean():.1f}ms p50={np.percentile(arr8, 50):.1f}ms p95={np.percentile(arr8, 95):.1f}ms rss={rss_c:.1f}MB",
            flush=True,
        )

    Path(args.out).write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"Saved {args.out}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("gpu-quant", "cpu-onnx"), required=True)
    ap.add_argument("--tv2", default="/content/models/tagger_v2_best.pt")
    ap.add_argument("--l2r", default="/content/models/lm_l2r_best.pt")
    ap.add_argument("--r2l", default="/content/models/lm_r2l_best.pt")
    ap.add_argument("--lm-vocab", default=os.path.join(VN_ROOT, "lm_vocab.json"))
    ap.add_argument("--vd-data", default=os.path.join(VN_ROOT, "v4_data"))
    ap.add_argument("--cpu-n", type=int, default=200)
    ap.add_argument("--out", default="/content/quant_results.json")
    args = ap.parse_args()
    return run_gpu_quant(args) if args.task == "gpu-quant" else run_cpu_onnx(args)


if __name__ == "__main__":
    raise SystemExit(main())
