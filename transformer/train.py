"""
Training and evaluation script for the Speech Transformer.
Selects checkpoints using validation loss only and evaluates the test set once at the end.

Examples:
    python train.py                                  # default config, seed 30
    python train.py --subsample 0 --out runs/sub0    # ablation without conv subsampling
    python train.py --seeds 30 31 32                 # multi-seed run (saves mean +/- std)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from model import SpeechTransformer

HERE = Path(__file__).resolve().parent
# Use EEEM030_DATA from the notebook if set; otherwise fall back to the local repo folder
DATA = Path(os.environ.get('EEEM030_DATA', HERE.parent / 'data_prep' / 'prepared'))


def load_split(data_dir: Path, name: str):
    with np.load(data_dir / f'{name}.npz', allow_pickle=False) as d:
        # Copy arrays so PyTorch gets writable tensors
        return (torch.from_numpy(d['sequences'].copy()),
                torch.from_numpy(d['lengths'].copy()),
                torch.from_numpy(d['labels'].copy()))


def range_floor(X, lengths, stats, top_db):
    """Clip each clip to at most `top_db` dB below its peak (similar to librosa's top_db).
    Mitigates the -100 dB digital-silence floor in development clips that is absent from noisier evaluation clips.
    """
    mean, std = stats
    X = X.clone()
    top_db = torch.as_tensor(top_db, dtype=X.dtype).expand(len(lengths))
    for i in range(len(lengths)):
        n = int(lengths[i])
        # Convert back to dB, apply the floor, then re-normalise with training stats
        db = X[i, :n] * std + mean
        db = torch.maximum(db, db.max() - top_db[i])
        X[i, :n] = (db - mean) / std
    return X


def utterance_norm(X, lengths, mode, eps=1e-5):
    """Extra per-clip normalisation over valid frames (leaves padding at 0).
    'level' removes overall loudness offset while preserving spectral shape;
    'cmvn' normalises each mel band separately.
    """
    X = X.clone()
    for i in range(len(lengths)):
        v = X[i, : int(lengths[i])]
        if mode == 'level':
            X[i, : int(lengths[i])] = v - v.mean()
        else:
            X[i, : int(lengths[i])] = (v - v.mean(0)) / (v.std(0) + eps)
    return X


def spec_augment(x, lengths, gen, max_t=10, max_f=8):
    """Apply one random time mask and one random frequency mask per clip.
    Fills masked regions with 0 (the dataset mean after normalisation).
    """
    x = x.clone()
    for i in range(x.shape[0]):
        L = int(lengths[i])
        t = int(torch.randint(0, max_t + 1, (1,), generator=gen))
        t0 = int(torch.randint(0, max(1, L - t), (1,), generator=gen))
        f = int(torch.randint(0, max_f + 1, (1,), generator=gen))
        f0 = int(torch.randint(0, 80 - f, (1,), generator=gen))
        x[i, t0:t0 + t, :] = 0.0
        x[i, :, f0:f0 + f] = 0.0
    return x


def vtlp(x, gen, max_warp=0.1):
    """Vocal tract length perturbation (Jaitly & Hinton, 2013) on the mel axis."""
    B, _, F = x.shape
    a = 1 - max_warp + 2 * max_warp * torch.rand(B, generator=gen)
    src = (torch.arange(F, dtype=x.dtype)[None, :] / a[:, None]).clamp(0, F - 1)
    lo = src.floor().long()
    hi = (lo + 1).clamp(max=F - 1)
    w = (src - lo).unsqueeze(1)
    lo = lo.unsqueeze(1).expand(-1, x.shape[1], -1)
    hi = hi.unsqueeze(1).expand(-1, x.shape[1], -1)
    return torch.gather(x, 2, lo) * (1 - w) + torch.gather(x, 2, hi) * w


def trim(x, lengths):
    # Slice off trailing frames that are padding for every clip in the batch
    return x[:, : int(lengths.max())]


@torch.no_grad()
def evaluate(model, X, L, y, batch=64):
    model.eval()
    losses, preds = [], []
    for i in range(0, len(y), batch):
        xb, lb = trim(X[i:i + batch], L[i:i + batch]), L[i:i + batch]
        logits = model(xb, lb)
        losses.append(nn.functional.cross_entropy(logits, y[i:i + batch], reduction='sum').item())
        preds.append(logits.argmax(1))
    preds = torch.cat(preds)
    return sum(losses) / len(y), (preds == y).float().mean().item(), preds


def train_one(args, seed, data, out: Path, data_raw=None, stats=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    mix_rng = np.random.default_rng(seed)
    (Xtr, Ltr, ytr), (Xva, Lva, yva), (Xte, Lte, yte) = data

    model = SpeechTransformer(d_model=args.d_model, n_heads=args.heads, d_ff=args.d_ff,
                              n_layers=args.layers, dropout=args.dropout,
                              subsample_layers=args.subsample)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Linear warmup followed by cosine decay over all training steps
    steps_per_epoch = int(np.ceil(len(ytr) / args.batch))
    total, warm = args.epochs * steps_per_epoch, args.warmup * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    hist = {k: [] for k in ('train_loss', 'train_acc', 'val_loss', 'val_acc', 'lr')}
    best, best_epoch, wait = float('inf'), 0, 0
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(ytr), generator=gen)
        for i in range(0, len(ytr), args.batch):
            idx = order[i:i + args.batch]
            xb, lb, yb = trim(Xtr[idx], Ltr[idx]), Ltr[idx], ytr[idx]

            if args.floor_aug:
                # Randomly vary the noise floor between 40 and 80 dB below peak during training
                raw = trim(data_raw[0][0][idx], lb)
                td = 40 + 40 * torch.rand(len(idx), generator=gen)
                xb = range_floor(raw, lb, stats, td)
                if args.utt_norm != 'none':
                    xb = utterance_norm(xb, lb, args.utt_norm)

            if args.vtlp > 0:
                xb = vtlp(xb, gen, args.vtlp)

            if args.specaugment:
                xb = spec_augment(xb, lb, gen)

            if args.mixup > 0:
                lam = float(mix_rng.beta(args.mixup, args.mixup))
                perm = torch.randperm(len(yb), generator=gen)
                xb = lam * xb + (1 - lam) * xb[perm]
                logits = model(xb, torch.maximum(lb, lb[perm]))
                loss = lam * loss_fn(logits, yb) + (1 - lam) * loss_fn(logits, yb[perm])
            else:
                loss = loss_fn(model(xb, lb), yb)

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        # Check metrics on clean training and validation splits
        tr_loss, tr_acc, _ = evaluate(model, Xtr, Ltr, ytr)
        va_loss, va_acc, _ = evaluate(model, Xva, Lva, yva)
        for k, v in zip(hist, (tr_loss, tr_acc, va_loss, va_acc, opt.param_groups[0]['lr'])):
            hist[k].append(v)

        # Save best checkpoint by validation loss and trigger early stopping if it stalls
        if va_loss < best - 1e-4:
            best, best_epoch, wait = va_loss, epoch, 0
            torch.save(model.state_dict(), out / 'best.pt')
        else:
            wait += 1
            if wait >= args.patience:
                break
    train_time = time.perf_counter() - t0

    # Reload best weights and run final evaluation on test set
    model.load_state_dict(torch.load(out / 'best.pt', map_location='cpu', weights_only=True))
    va_loss, va_acc, _ = evaluate(model, Xva, Lva, yva)
    te_loss, te_acc, te_pred = evaluate(model, Xte, Lte, yte)
    cm = np.zeros((11, 11), dtype=int)
    for t, p in zip(yte.tolist(), te_pred.tolist()):
        cm[t, p] += 1

    # Save attention maps on 11 validation clips for Section 11 visualisation
    model.eval()
    with torch.no_grad():
        idx = torch.arange(0, len(yva), 6)[:11]
        _, attn, sub_len = model(trim(Xva[idx], Lva[idx]), Lva[idx], return_attention=True)
    np.savez(out / 'attention_examples.npz', val_index=idx.numpy(), labels=yva[idx].numpy(),
             frames=Lva[idx].numpy(), subsampled_frames=sub_len.numpy(),
             **{f'layer{i + 1}': a.numpy() for i, a in enumerate(attn)})

    result = dict(seed=seed, parameters=model.n_parameters(), epochs_run=len(hist['val_loss']),
                  best_epoch=best_epoch, train_time_s=round(train_time, 2),
                  val_loss=va_loss, val_acc=va_acc, test_loss=te_loss, test_acc=te_acc,
                  confusion_matrix=cm.tolist())
    json.dump(hist, open(out / 'history.json', 'w'))
    json.dump(result, open(out / 'result.json', 'w'), indent=1)
    return result, hist


def plot(hist, result, cm_words, out: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Training and validation loss/accuracy curves
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    e = np.arange(1, len(hist['val_loss']) + 1)
    for a, key, name in ((ax[0], 'loss', 'Cross-entropy loss'), (ax[1], 'acc', 'Accuracy')):
        a.plot(e, hist[f'train_{key}'], label='Training')
        a.plot(e, hist[f'val_{key}'], label='Validation')
        a.axvline(result['best_epoch'], ls='--', c='grey', lw=1, label='Selected epoch')
        a.set_xlabel('Epoch'); a.set_ylabel(name); a.grid(alpha=0.3); a.legend()
    fig.suptitle(f"Transformer (seed {result['seed']}): test accuracy {result['test_acc']:.1%}")
    fig.tight_layout(); fig.savefig(out / 'curves.png', dpi=150); plt.close(fig)

    # Test confusion matrix
    cm = np.array(result['confusion_matrix'])
    fig, a = plt.subplots(figsize=(6, 5.4))
    a.imshow(cm, cmap='Blues')
    a.set_xticks(range(11), cm_words, rotation=45, ha='right'); a.set_yticks(range(11), cm_words)
    for i in range(11):
        for j in range(11):
            if cm[i, j]:
                a.text(j, i, cm[i, j], ha='center', va='center',
                       color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=8)
    a.set_xlabel('Predicted'); a.set_ylabel('True'); a.set_title('Transformer test confusion matrix')
    fig.tight_layout(); fig.savefig(out / 'confusion.png', dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--out', type=Path, default=HERE / 'runs' / 'default')
    p.add_argument('--seeds', type=int, nargs='+', default=[30])
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--patience', type=int, default=30)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--warmup', type=int, default=5, help='warm-up epochs')
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--label-smoothing', type=float, default=0.0)
    p.add_argument('--d-model', type=int, default=64)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--d-ff', type=int, default=128)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--subsample', type=int, default=2, help='number of stride-2 conv layers (0, 1, 2)')
    p.add_argument('--no-specaugment', dest='specaugment', action='store_false')
    p.add_argument('--vtlp', type=float, default=0.0, help='max mel-axis warp factor for VTLP (0 = off)')
    p.add_argument('--mixup', type=float, default=0.0, help='Beta(a, a) parameter for mixup (0 = off)')
    p.add_argument('--top-db', type=float, default=0, help='dynamic-range floor below each clip peak; 0 = off')
    p.add_argument('--floor-aug', action='store_true', help='random 40-80 dB floor on training clips')
    p.add_argument('--utt-norm', choices=['none', 'level', 'cmvn'], default='level',
                   help='extra per-utterance normalisation (see utterance_norm)')
    args = p.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    data = [load_split(args.data, s) for s in ('train', 'validation', 'test')]
    with np.load(args.data / 'normalisation.npz') as n:
        stats = (torch.from_numpy(n['mean']).float(), torch.from_numpy(n['std']).float())

    if args.top_db > 0:
        data = [(range_floor(X, L, stats, args.top_db), L, y) for X, L, y in data]
    data_raw = data  # Keep a copy before per-utterance norm in case floor_aug is enabled
    if args.utt_norm != 'none':
        data = [(utterance_norm(X, L, args.utt_norm), L, y) for X, L, y in data]

    words = json.load(open(args.data / 'labels.json'))
    results = []
    for seed in args.seeds:
        out = args.out / f'seed{seed}'
        out.mkdir(parents=True, exist_ok=True)
        res, hist = train_one(args, seed, data, out, data_raw, stats)
        plot(hist, res, words, out)
        results.append(res)
        print(f"seed {seed}: params {res['parameters']:,}  best epoch {res['best_epoch']}  "
              f"val acc {res['val_acc']:.3f}  test acc {res['test_acc']:.3f}  ({res['train_time_s']} s)")

    summary = dict(
        config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        environment=dict(python=platform.python_version(), torch=torch.__version__,
                         numpy=np.__version__, threads=torch.get_num_threads(),
                         platform=platform.platform()),
        parameters=results[0]['parameters'],
        val_acc_mean=float(np.mean([r['val_acc'] for r in results])),
        val_acc_std=float(np.std([r['val_acc'] for r in results])),
        test_acc_mean=float(np.mean([r['test_acc'] for r in results])),
        test_acc_std=float(np.std([r['test_acc'] for r in results])),
        runs=[{k: v for k, v in r.items() if k != 'confusion_matrix'} for r in results])
    json.dump(summary, open(args.out / 'summary.json', 'w'), indent=1)
    print(f"mean over {len(results)} seed(s): val {summary['val_acc_mean']:.3f} +/- {summary['val_acc_std']:.3f}  "
          f"test {summary['test_acc_mean']:.3f} +/- {summary['test_acc_std']:.3f}")


if __name__ == '__main__':
    main()
