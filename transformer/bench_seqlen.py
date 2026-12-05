"""
Self-attention forms a T' x T' score matrix per head and layer, so its cost grows with T'^2:
    QK^T and (weights)V together take about 2 * 2 * T'^2 * d multiply-adds per layer and utterance.
Each stride-2 conv layer halves T', so the attention cost drops about 4x per layer.

    python bench_seqlen.py           # writes runs/bench_seqlen.json and runs/bench_seqlen.png
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from model import SpeechTransformer

HERE = Path(__file__).resolve().parent


@torch.no_grad()
def time_forward(model, x, lengths, reps=50):
    model.eval()
    for _ in range(5):
        model(x, lengths)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        model(x, lengths)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def main(T=93, B=16, d=64, layers=2):
    torch.manual_seed(0)
    torch.set_num_threads(1)                                  # stable single-thread timings
    rows = []
    for T_in in (T, 4 * T):                                   # real test length, and a 4x longer input
        x = torch.randn(B, T_in, 80)
        lengths = torch.full((B,), T_in)
        for sub in (0, 1, 2):
            m = SpeechTransformer(d_model=d, n_layers=layers, subsample_layers=sub)
            Tp = int(m.front.out_lengths(torch.tensor([T_in]))[0])
            attn_macs = layers * 2 * Tp * Tp * d              # QK^T + AV, per utterance
            ms = 1e3 * time_forward(m, x, lengths)
            rows.append(dict(T_in=T_in, subsample_layers=sub, T_prime=Tp, parameters=m.n_parameters(),
                             attention_macs=attn_macs, forward_ms_batch16=round(ms, 3)))
            print(f"T={T_in:4d}  sub={sub}  T'={Tp:4d}  params={m.n_parameters():,}  "
                  f"attn MACs/utt={attn_macs:>11,}  forward={ms:7.2f} ms / batch of {B}")
    out = HERE / 'runs'
    out.mkdir(exist_ok=True)
    json.dump(rows, open(out / 'bench_seqlen.json', 'w'), indent=1)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for T_in, mk in ((T, 'o-'), (4 * T, 's--')):
        r = [x for x in rows if x['T_in'] == T_in]
        ax[0].plot([x['T_prime'] for x in r], [x['attention_macs'] / 1e6 for x in r], mk, label=f'input T = {T_in}')
        ax[1].plot([x['T_prime'] for x in r], [x['forward_ms_batch16'] for x in r], mk, label=f'input T = {T_in}')
    ax[0].set_ylabel('Attention multiply-adds per utterance (millions)')
    ax[1].set_ylabel(f'Forward time, batch {B} (ms, 1 CPU thread)')
    for a in ax:
        a.set_xscale('log', base=2); a.set_yscale('log'); a.set_xlabel("Sequence length after subsampling T'")
        a.grid(alpha=0.3, which='both'); a.legend()
    fig.tight_layout(); fig.savefig(out / 'bench_seqlen.png', dpi=150)


if __name__ == '__main__':
    main()
