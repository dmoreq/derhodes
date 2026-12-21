"""Train TaggerV2 (punct-aware bidirectional RoPE tagger) on packed lm_data windows.

Usage:
  python train_tagger_v2.py DATADIR MINUTES
  env: INIT, D (512), LAYERS (8), HEADS (8), D_FF (1536), LR (8e-4), WARM (1500),
       B (64), GRAD_ACCUM (1), SEQ (256), OUT_CKPT, OUT_BEST
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tagger_v2 import K_MAX, TaggerV2, build_tagger_tables, packed_sent_mask_and_pos

torch.manual_seed(0)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True


def main() -> int:
    data_dir = sys.argv[1]
    minutes = float(sys.argv[2])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab_path = f"{data_dir}/lm_vocab.json"
    tbl = build_tagger_tables(vocab_path, K_MAX)
    tid_to_key = tbl["tid_to_key"].to(dev)
    tid_to_slot = tbl["tid_to_slot"].to(dev)
    cand = tbl["cand"]

    d = int(os.environ.get("D", "512"))
    layers = int(os.environ.get("LAYERS", "8"))
    heads = int(os.environ.get("HEADS", "8"))
    d_ff = int(os.environ.get("D_FF", "1536"))
    seq_len = int(os.environ.get("SEQ", "256"))
    B = int(os.environ.get("B", "64"))
    grad_accum = int(os.environ.get("GRAD_ACCUM", "1"))
    LR = float(os.environ.get("LR", "8e-4"))
    warm = int(os.environ.get("WARM", "1500"))
    out_ckpt = os.environ.get("OUT_CKPT", "/content/tagger_v2_ckpt.pt")
    out_best = os.environ.get("OUT_BEST", "/content/tagger_v2_best.pt")

    cfg = {
        "n_keys": tbl["n_keys"],
        "n_forms": tbl["n_forms"],
        "d": d,
        "layers": layers,
        "heads": heads,
        "d_ff": d_ff,
        "max_len": seq_len,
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
        f"Loaded train_toks={n_tr:,} val_toks={n_va:,} n_keys={tbl['n_keys']} n_forms={tbl['n_forms']} "
        f"d={d} L={layers} H={heads} ff={d_ff} seq={seq_len} B={B} ga={grad_accum} LR={LR}",
        flush=True,
    )

    m = TaggerV2(
        n_keys=tbl["n_keys"],
        n_forms=tbl["n_forms"],
        cand=cand,
        d=d,
        layers=layers,
        heads=heads,
        d_ff=d_ff,
        max_len=seq_len,
        dropout=0.05,
    ).to(dev)
    init = os.environ.get("INIT")
    if init and os.path.exists(init):
        sd = torch.load(init, map_location=dev)
        m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
        print(f"Resumed from {init}", flush=True)
    n_params = sum(p.numel() for p in m.parameters()) / 1e6
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"params={n_params:.2f}M device={dev_name}", flush=True)

    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    def sample_batch(t_arr, c_arr, rng, bs):
        starts = rng.integers(0, len(t_arr) - seq_len, size=bs)
        tk = np.stack([t_arr[s : s + seq_len] for s in starts]).astype(np.int64)
        cs = np.stack([c_arr[s : s + seq_len] for s in starts]).astype(np.int64)
        if dev.type == "cuda":
            return (
                torch.from_numpy(tk).pin_memory().to(dev, non_blocking=True),
                torch.from_numpy(cs).pin_memory().to(dev, non_blocking=True),
            )
        return torch.from_numpy(tk).to(dev), torch.from_numpy(cs).to(dev)

    @torch.no_grad()
    def eval_val():
        m.eval()
        ok = tot = 0
        n_win = min(64, (n_va - seq_len) // seq_len)
        for i in range(0, n_win, 16):
            j_end = min(i + 16, n_win)
            tk = torch.from_numpy(
                np.stack([va_t[j * seq_len : (j + 1) * seq_len] for j in range(i, j_end)]).astype(
                    np.int64
                )
            ).to(dev)
            cs = torch.from_numpy(
                np.stack([va_c[j * seq_len : (j + 1) * seq_len] for j in range(i, j_end)]).astype(
                    np.int64
                )
            ).to(dev)
            keys = tid_to_key[tk]
            gold = tid_to_slot[tk]
            attn_mask, pos = packed_sent_mask_and_pos(tk, seq_len)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                logits = m(keys, cs, pos=pos, attn_mask=attn_mask)
            pred = logits.argmax(-1)
            mask = gold >= 0
            ok += int((pred[mask] == gold[mask]).sum().item())
            tot += int(mask.sum().item())
        m.train()
        return ok / max(tot, 1)

    def save_fp16(path: str):
        torch.save(
            {k: (v.half() if v.is_floating_point() else v) for k, v in m.state_dict().items()}, path
        )

    rng = np.random.default_rng(int(time.time()) & 0xFFFF)
    t0 = last = ck = time.time()
    total_s = minutes * 60.0
    step = seen_toks = 0
    ema = None
    best_acc = 0.0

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
        step_loss = 0.0
        for _ in range(grad_accum):
            tk, cs = sample_batch(tr_t, tr_c, rng, B)
            keys = tid_to_key[tk]
            gold = tid_to_slot[tk]
            attn_mask, pos = packed_sent_mask_and_pos(tk, seq_len)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                logits = m(keys, cs, pos=pos, attn_mask=attn_mask)
                loss = (
                    F.cross_entropy(
                        logits.float().reshape(-1, K_MAX), gold.reshape(-1), ignore_index=-1
                    )
                    / grad_accum
                )
            scaler.scale(loss).backward()
            step_loss += float(loss.item())
            seen_toks += B * seq_len

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        ema = step_loss if ema is None else 0.98 * ema + 0.02 * step_loss
        step += 1

        if time.time() - last >= 60.0 or step == 5:
            last = time.time()
            el = last - t0
            acc = eval_val()
            mem_gb = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0
            tag = ""
            if acc > best_acc:
                best_acc = acc
                save_fp16(out_best)
                tag = " *BEST*"
            print(
                f"step {step:5d} {el / 60:5.1f}/{minutes:.0f}m ({frac:4.0%}) "
                f"loss={ema:.4f} lr={lr:.2e} val_acc={acc:.4f} tok/s={seen_toks / el:,.0f} "
                f"ep={seen_toks / n_tr:.2f} vram={mem_gb:.1f}G{tag}",
                flush=True,
            )
        if time.time() - ck >= 300.0:
            ck = time.time()
            save_fp16(out_ckpt)

    save_fp16(out_ckpt)
    acc = eval_val()
    if acc > best_acc:
        best_acc = acc
        save_fp16(out_best)
    print(
        f"DONE steps={step} seen_toks={seen_toks:,} final_acc={acc:.4f} best_acc={best_acc:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
