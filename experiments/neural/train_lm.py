"""Train AccentedLM on Colab T4 GPU with fp16 AMP, cosine LR, and periodic checkpointing.

Usage:
  python train_lm.py DATADIR MINUTES
  env: INIT, D (512), LAYERS (8), HEADS (8), D_FF (1536), LR (6e-4), WARM (1500),
       B (64), GRAD_ACCUM (1), SEQ (256), W_CASE (0.5), REVERSE (0), OUT_CKPT, OUT_BEST
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_model import AccentedLM

torch.manual_seed(0)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True


def main() -> int:
    data_dir = sys.argv[1]
    minutes = float(sys.argv[2])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta = json.loads(Path(f"{data_dir}/lm_meta.json").read_text(encoding="utf-8"))
    V = int(meta["vocab_size"])
    d = int(os.environ.get("D", "512"))
    layers = int(os.environ.get("LAYERS", "8"))
    heads = int(os.environ.get("HEADS", "8"))
    d_ff = int(os.environ.get("D_FF", "1536"))
    seq_len = int(os.environ.get("SEQ", "256"))
    B = int(os.environ.get("B", "64"))
    grad_accum = int(os.environ.get("GRAD_ACCUM", "1"))
    reverse = int(os.environ.get("REVERSE", "0")) == 1
    LR = float(os.environ.get("LR", "6e-4"))
    warm = int(os.environ.get("WARM", "1500"))
    w_case = float(os.environ.get("W_CASE", "0.5"))
    out_ckpt = os.environ.get("OUT_CKPT", "/content/lm_ckpt.pt")
    out_best = os.environ.get("OUT_BEST", "/content/lm_best.pt")

    cfg = {
        "vocab_size": V,
        "d": d,
        "layers": layers,
        "heads": heads,
        "d_ff": d_ff,
        "max_len": seq_len,
        "reverse": reverse,
    }
    with open(out_best + ".json", "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)

    tr_t = np.memmap(f"{data_dir}/train_toks.bin", dtype=np.uint16, mode="r")
    tr_c = np.memmap(f"{data_dir}/train_case.bin", dtype=np.uint8, mode="r")
    va_t = np.memmap(f"{data_dir}/val_toks.bin", dtype=np.uint16, mode="r")
    va_c = np.memmap(f"{data_dir}/val_case.bin", dtype=np.uint8, mode="r")
    n_tr = len(tr_t)
    n_va = len(va_t)
    print(
        f"Loaded train_toks={n_tr:,} val_toks={n_va:,} V={V} d={d} L={layers} H={heads} ff={d_ff} "
        f"seq={seq_len} B={B} ga={grad_accum} rev={int(reverse)} LR={LR} w_case={w_case}",
        flush=True,
    )

    m = AccentedLM(
        vocab_size=V, d=d, layers=layers, heads=heads, d_ff=d_ff, max_len=seq_len, dropout=0.05
    ).to(dev)
    init = os.environ.get("INIT")
    if init and os.path.exists(init):
        sd = torch.load(init, map_location=dev)
        m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
        print(f"Resumed from {init}", flush=True)
    n_params = sum(p.numel() for p in m.parameters()) / 1e6
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"params={n_params:.2f}M device={dev_name}", flush=True)

    opt = torch.optim.AdamW(m.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    def sample_batch(t_arr, c_arr, rng, bs):
        starts = rng.integers(0, len(t_arr) - seq_len, size=bs)
        tk = np.stack([t_arr[s : s + seq_len] for s in starts]).astype(np.int64)
        cs = np.stack([c_arr[s : s + seq_len] for s in starts]).astype(np.int64)
        if reverse:
            tk = tk[:, ::-1].copy()
            cs = cs[:, ::-1].copy()
        if dev.type == "cuda":
            return (
                torch.from_numpy(tk).pin_memory().to(dev, non_blocking=True),
                torch.from_numpy(cs).pin_memory().to(dev, non_blocking=True),
            )
        return torch.from_numpy(tk).to(dev), torch.from_numpy(cs).to(dev)

    @torch.no_grad()
    def eval_val():
        m.eval()
        tot_tok_nll = tot_tok = tot_case_ok = tot_case = 0.0
        n_win = min(64, (n_va - seq_len) // seq_len)
        for i in range(0, n_win, 16):
            j_end = min(i + 16, n_win)
            tk = np.stack([va_t[j * seq_len : (j + 1) * seq_len] for j in range(i, j_end)]).astype(
                np.int64
            )
            cs = np.stack([va_c[j * seq_len : (j + 1) * seq_len] for j in range(i, j_end)]).astype(
                np.int64
            )
            if reverse:
                tk = tk[:, ::-1].copy()
                cs = cs[:, ::-1].copy()
            t_in = torch.from_numpy(tk).to(dev)
            c_in = torch.from_numpy(cs).to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                lt, lc = m(t_in, c_in)
            tgt_t = t_in[:, 1:]
            tgt_c = c_in[:, 1:]
            nll = F.cross_entropy(
                lt.float().reshape(-1, V), tgt_t.reshape(-1), ignore_index=0, reduction="sum"
            )
            tot_tok_nll += float(nll.item())
            tot_tok += float((tgt_t != 0).sum().item())
            cmask = (tgt_t >= 24) & (tgt_c < 3)
            if cmask.any():
                pred_c = lc.argmax(-1)
                tot_case_ok += float((pred_c[cmask] == tgt_c[cmask]).sum().item())
                tot_case += float(cmask.sum().item())
        m.train()
        ppl = math.exp(min(tot_tok_nll / max(tot_tok, 1.0), 20.0))
        cacc = tot_case_ok / max(tot_case, 1.0)
        return ppl, cacc

    def save_fp16(path: str):
        torch.save(
            {k: (v.half() if v.is_floating_point() else v) for k, v in m.state_dict().items()}, path
        )

    rng = np.random.default_rng(int(time.time()) & 0xFFFF)
    t0 = last = ck = time.time()
    total_s = minutes * 60.0
    step = seen_toks = 0
    ema_t = ema_c = None
    best_ppl = float("inf")

    while time.time() - t0 < total_s:
        frac = (time.time() - t0) / total_s
        lr = (
            LR
            * min(1.0, (step + 1) / warm)
            * (0.1 + 0.45 * (1.0 + math.cos(math.pi * min(frac, 1.0))))
        )
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_lt = 0.0
        step_lc = 0.0
        for _ in range(grad_accum):
            t_in, c_in = sample_batch(tr_t, tr_c, rng, B)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                lt, lc = m(t_in, c_in)
                tgt_t = t_in[:, 1:]
                tgt_c = c_in[:, 1:]
                loss_t = F.cross_entropy(
                    lt.float().reshape(-1, V), tgt_t.reshape(-1), ignore_index=0
                )
                cmask = (tgt_t >= 24) & (tgt_c < 3)
                loss_c = (
                    F.cross_entropy(lc.float()[cmask], tgt_c[cmask])
                    if cmask.any()
                    else loss_t * 0.0
                )
                loss = (loss_t + w_case * loss_c) / grad_accum
            scaler.scale(loss).backward()
            step_lt += float(loss_t.item()) / grad_accum
            step_lc += float(loss_c.item()) / grad_accum
            seen_toks += B * (seq_len - 1)

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        ema_t = step_lt if ema_t is None else 0.98 * ema_t + 0.02 * step_lt
        ema_c = step_lc if ema_c is None else 0.98 * ema_c + 0.02 * step_lc
        step += 1

        if time.time() - last >= 60.0 or step == 5:
            last = time.time()
            el = last - t0
            ppl, cacc = eval_val()
            mem_gb = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0
            tag = ""
            if ppl < best_ppl:
                best_ppl = ppl
                save_fp16(out_best)
                tag = " *BEST*"
            print(
                f"step {step:5d} {el / 60:5.1f}/{minutes:.0f}m ({frac:4.0%}) "
                f"lt={ema_t:.3f} lc={ema_c:.3f} lr={lr:.2e} "
                f"val_ppl={ppl:.2f} val_cacc={cacc:.4f} tok/s={seen_toks / el:,.0f} "
                f"ep={seen_toks / n_tr:.2f} vram={mem_gb:.1f}G{tag}",
                flush=True,
            )
        if time.time() - ck >= 300.0:
            ck = time.time()
            save_fp16(out_ckpt)

    save_fp16(out_ckpt)
    ppl, cacc = eval_val()
    if ppl < best_ppl:
        best_ppl = ppl
        save_fp16(out_best)
    print(
        f"DONE steps={step} seen_toks={seen_toks:,} final_ppl={ppl:.2f} best_ppl={best_ppl:.2f} final_cacc={cacc:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
