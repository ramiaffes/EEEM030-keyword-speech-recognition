"""
Baseline MLP comparison using the same seeds, optimiser, LR schedule, and early stopping as train.py.
Recomputes the 160-D pooled features (80 band means + 80 band maxes) from the sequences to apply
identical per-utterance normalisation for a controlled comparison against the Transformer.

Usage:
    python compare_mlp.py   # saves results to runs/mlp_none and runs/mlp_level
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
# Import Part 3's TorchFFN from EEEM030_FFN (or fall back to the sibling folder)
sys.path.insert(0, os.environ.get('EEEM030_FFN', str(HERE.parent / 'ffn_model')))
from ffn import TorchFFN  # noqa: E402
from train import DATA, load_split, utterance_norm  # noqa: E402


def pool(X, L):
    # Collapse each variable-length clip into a 160-D vector: 80 means followed by 80 maxes
    out = []
    for i in range(len(L)):
        v = X[i, : int(L[i])]
        out.append(torch.cat([v.mean(0), v.max(0).values]))
    return torch.stack(out)


def run(mode, seed, epochs=150, patience=30, batch=16, lr=1e-3, warmup=5, wd=1e-2):
    data = [load_split(DATA, s) for s in ('train', 'validation', 'test')]
    if mode != 'none':
        data = [(utterance_norm(X, L, mode), L, y) for X, L, y in data]
    (Xtr, ytr), (Xva, yva), (Xte, yte) = [(pool(X, L), y) for X, L, y in data]

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = TorchFFN(dropout=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    # Same linear warmup + cosine decay schedule used for the Transformer
    spe = int(np.ceil(len(ytr) / batch))
    total, warm = epochs * spe, warmup * spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))

    def ev(X, y):
        model.eval()
        with torch.no_grad():
            z = model(X)
            return nn.functional.cross_entropy(z, y).item(), (z.argmax(1) == y).float().mean().item()

    best, state, wait, t0 = float('inf'), None, 0, time.perf_counter()
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(ytr), generator=gen)
        for i in range(0, len(ytr), batch):
            idx = order[i:i + batch]
            loss = nn.functional.cross_entropy(model(Xtr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()

        # Keep the weights with the lowest validation loss and stop early if it stalls
        vl, _ = ev(Xva, yva)
        if vl < best - 1e-4:
            best, wait = vl, 0
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    t = time.perf_counter() - t0

    # Reload best validation checkpoint and evaluate once on test
    model.load_state_dict(state)
    return dict(seed=seed, val_acc=ev(Xva, yva)[1], test_acc=ev(Xte, yte)[1], train_time_s=round(t, 2),
                parameters=sum(p.numel() for p in model.parameters()))


if __name__ == '__main__':
    # Run both without and with per-utterance level normalisation across 3 seeds
    for mode in ('none', 'level'):
        res = [run(mode, s) for s in (30, 31, 32)]
        va, te = [r['val_acc'] for r in res], [r['test_acc'] for r in res]
        summary = dict(utt_norm=mode, parameters=res[0]['parameters'],
                       val_acc_mean=float(np.mean(va)), val_acc_std=float(np.std(va)),
                       test_acc_mean=float(np.mean(te)), test_acc_std=float(np.std(te)), runs=res)
        out = HERE / 'runs' / f'mlp_{mode}'
        out.mkdir(parents=True, exist_ok=True)
        json.dump(summary, open(out / 'summary.json', 'w'), indent=1)
        print(f"MLP utt_norm={mode}: params {res[0]['parameters']:,}  val {np.mean(va):.3f} +/- {np.std(va):.3f}  "
              f"test {np.mean(te):.3f} +/- {np.std(te):.3f}")
