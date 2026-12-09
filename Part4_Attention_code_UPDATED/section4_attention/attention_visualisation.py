"""
attention_visualisation.py
Part 4.3: apply self-attention to sequences of log-mel frames and visualise
the attention weights for a few utterances.

Two complementary views
  A. Parameter-free self-attention.  Q = K = V = standardised log-mel frames
     (d_k = 80). Nothing is learned, so A[t, t'] is a softmax over the
     similarity between frames t and t' and shows the segment structure of
     the word (silence / aspiration / vowel / closure / burst).
  B. Trained attention probe.  frame embedding -> multi-head self-attention
     (our MultiHeadSelfAttention) + residual -> attention pooling (our
     AttentionPooling) -> linear layer -> log-softmax over the 11 words.
     After training, the self-attention maps and the pooling weights show
     which frames the classifier relies on, i.e. "what does the model attend
     to for a given word".
  Plotting attention from randomly initialised W_q, W_k is avoided on purpose:
  that pattern reflects the random weights, not the speech.

Optional ablation (--ablation): the same probe with (i) no attention at all
(frame FFN + mean pooling), (ii) self-attention + mean pooling, (iii)
self-attention + attention pooling, each over several seeds.

Usage
  python attention_visualisation.py --prepared-dir ../data_prep/prepared --ablation
  python attention_visualisation.py --data-dir PATH_TO_DEV_DATA --speaker-regex "spk(\d+)"
  python attention_visualisation.py --synthetic           # stand-in data, pipeline test only
Outputs go to outputs/ (figures, metrics.json, run log).
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from attention import (AttentionPooling, MultiHeadSelfAttention, scaled_dot_product_attention,
                       sinusoidal_positional_encoding)
from features import (HOP, SR, WORDS, frame_energy_db, load_dataset, pad_batch, speech_region,
                      split_indices)
from plotstyle import ATTN_CMAP, ORANGE, SERIES, SPEC_CMAP, TEXT, TEXT_2, plt

FRAME_SEC = HOP / SR  # 0.01 s
LABELS = None        # set in main(); integer word labels 0..10 for every utterance


# =============================================================================
# Model
# =============================================================================
class AttentionProbe(nn.Module):
    """variant:
        'ffn_meanpool'  frame-wise FFN, mean over time, linear     (no attention)
        'sa_meanpool'   + one multi-head self-attention layer, mean over time
        'sa_attnpool'   + self-attention, attention pooling      (main model)
    """

    def __init__(self, n_in=80, d_model=64, n_heads=4, n_classes=11,
                 variant="sa_attnpool", pos_enc=False, dropout=0.1):
        super().__init__()
        self.variant, self.pos_enc = variant, pos_enc
        self.embed = nn.Sequential(nn.Linear(n_in, d_model), nn.ReLU(), nn.Dropout(dropout))
        self.sa = MultiHeadSelfAttention(d_model, n_heads) if variant != "ffn_meanpool" else None
        self.pool = AttentionPooling(d_model) if variant == "sa_attnpool" else None
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_classes))
        self.register_buffer("pe", sinusoidal_positional_encoding(2000, d_model), persistent=False)

    def forward(self, x, mask):
        """x: (B, T, 80) standardised log-mel, mask: (B, T) bool.
        Returns log-probabilities (B, 11) and a dict of attention weights."""
        h = self.embed(x)                                        # (B, T, D)
        if self.pos_enc:
            h = h + self.pe[: h.size(1)]
        sa_w = None
        if self.sa is not None:
            z, sa_w = self.sa(h, mask)                           # (B, T, D), (B, h, T, T)
            h = h + z                                            # residual connection
        if self.pool is not None:
            pooled, pool_w = self.pool(h, mask)                  # (B, D), (B, T)
        else:
            m = mask.unsqueeze(-1).to(h.dtype)
            pooled = (h * m).sum(1) / m.sum(1)                   # masked mean over time
            pool_w = mask.to(h.dtype) / mask.sum(1, keepdim=True)
        return F.log_softmax(self.head(pooled), dim=-1), dict(self_attn=sa_w, pool=pool_w)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================
# Data helpers
# =============================================================================
def standardise(feats, mean, std):
    return [((f - mean) / std).astype(np.float32) for f in feats]


def load_prepared_dataset(prepared_dir: Path):
    """Load Part 2's speaker-independent prepared splits (data_prep/prepared/).

    Returns raw log-mel dB sequences (reconstructed from training stats for
    spectrogram/energy visualisation), already-standardised feature sequences,
    integer labels, and (train_idx, val_idx, test_idx).
    """
    with np.load(prepared_dir / "normalisation.npz", allow_pickle=False) as norm:
        mean = norm["mean"].astype(np.float32)
        std = norm["std"].astype(np.float32)

    labels_path = prepared_dir / "labels.json"
    if labels_path.exists():
        labels_json = json.loads(labels_path.read_text(encoding="utf-8"))
        expected = [w.replace("'", "").lower() for w in WORDS]
        actual = [w.replace("'", "").lower() for w in labels_json]
        assert actual == expected, f"Label order mismatch: {labels_json} vs {WORDS}"

    raw, std_feats, all_labels, splits = [], [], [], []
    offset = 0
    for name in ("train", "validation", "test"):
        with np.load(prepared_dir / f"{name}.npz", allow_pickle=False) as d:
            seqs = d["sequences"]
            lens = d["lengths"]
            ys = d["labels"]
            for i in range(len(ys)):
                n = int(lens[i])
                x_std = seqs[i, :n].astype(np.float32).copy()
                x_db = (x_std * std + mean).astype(np.float32)
                std_feats.append(x_std)
                raw.append(x_db)
            all_labels.append(ys.astype(np.int64))
            splits.append(np.arange(offset, offset + len(ys), dtype=np.int64))
            offset += len(ys)

    return raw, std_feats, np.concatenate(all_labels), tuple(splits)


def _frame_energy_db(spec, is_db: bool):
    """Total energy per frame in dB (exact log-sum-exp for dB mel spectrograms)."""
    if not is_db:
        return frame_energy_db(spec)
    scale = np.log(10.0) / 10.0
    x = spec.astype(np.float64) * scale
    m = x.max(axis=1, keepdims=True)
    return ((m[:, 0] + np.log(np.exp(x - m).sum(axis=1))) / scale).astype(np.float32)


def _speech_region(spec, drop_db: float, is_db: bool):
    if not is_db:
        return speech_region(spec, drop_db)
    e = _frame_energy_db(spec, is_db=True)
    return e >= (e.max() - drop_db)


def batches(feats, labels, idx, batch_size, shuffle, rng):
    idx = np.array(idx)
    if shuffle:
        idx = idx[rng.permutation(len(idx))]
    for s in range(0, len(idx), batch_size):
        b = idx[s:s + batch_size]
        X, L = pad_batch([feats[i] for i in b])
        mask = np.arange(X.shape[1])[None, :] < L[:, None]
        yield torch.from_numpy(X), torch.from_numpy(mask), torch.from_numpy(labels[b]), b


@torch.no_grad()
def evaluate(model, feats, labels, idx, batch_size=64):
    model.eval()
    tot_loss, preds, ys = 0.0, [], []
    for X, M, y, _ in batches(feats, labels, idx, batch_size, False, None):
        logp, _ = model(X, M)
        tot_loss += F.nll_loss(logp, y, reduction="sum").item()
        preds.append(logp.argmax(-1).numpy()); ys.append(y.numpy())
    preds, ys = np.concatenate(preds), np.concatenate(ys)
    return tot_loss / len(idx), (preds == ys).mean(), preds


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def train(variant, seed, feats, labels, split, args, log):
    set_seed(seed)
    tr, va, te = split
    model = AttentionProbe(d_model=args.d_model, n_heads=args.heads, variant=variant,
                           pos_enc=args.pos_enc, dropout=args.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(seed)
    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    best, best_state, bad = (-1.0, np.inf), None, 0
    best_epoch = 1
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        tot, correct = 0.0, 0
        for X, M, y, _ in batches(feats, labels, tr, args.batch_size, True, rng):
            logp, _ = model(X, M)
            loss = F.nll_loss(logp, y)            # log-softmax + NLL (brief's hint)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(y); correct += (logp.argmax(-1) == y).sum().item()
        vl, vacc, _ = evaluate(model, feats, labels, va)
        hist["train_loss"].append(tot / len(tr)); hist["train_acc"].append(correct / len(tr))
        hist["val_loss"].append(vl); hist["val_acc"].append(float(vacc))
        if (vacc, -vl) > (best[0], -best[1]):     # early stopping on val acc, ties by val loss
            best, bad = (vacc, vl), 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = ep + 1
        else:
            bad += 1
            if bad >= args.patience:
                break
    train_time = time.time() - t0
    model.load_state_dict(best_state)
    tl, tacc, tpred = evaluate(model, feats, labels, te)
    log(f"  {variant:13s} seed {seed}: params {n_params(model):6d}  best epoch {best_epoch:3d}  "
        f"val acc {best[0]:.3f}  test acc {tacc:.3f}  ({train_time:.1f} s)")
    return model, hist, dict(variant=variant, seed=seed, params=n_params(model),
                             best_epoch=best_epoch, val_acc=float(best[0]), test_acc=float(tacc),
                             test_loss=float(tl), train_time_s=train_time), tpred


# =============================================================================
# Plotting
# =============================================================================
def _spec(ax, logmel, title=None):
    T = logmel.shape[0]
    ax.imshow(logmel.T, origin="lower", aspect="auto", cmap=SPEC_CMAP,
              extent=[0, T * FRAME_SEC, 0, logmel.shape[1]])
    ax.set_ylabel("mel bin")
    if title:
        ax.set_title(title, loc="left")


def _attn(ax, A, T, xlabel=True):
    sec = T * FRAME_SEC
    im = ax.imshow(A, cmap=ATTN_CMAP, vmin=0, vmax=max(A.max(), 1e-6), aspect="auto",
                   extent=[0, sec, sec, 0], interpolation="nearest")
    ax.set_ylabel("query time (s)")
    if xlabel:
        ax.set_xlabel("key time (s)")
    return im


def fig_parameter_free(raw, std_feats, idx_show, path, data_note, tau=0.1):
    """Row 2: plain scaled dot-product attention with Q = K = V = X.
    Row 3: the same function on L2-normalised frames with temperature tau, so the
    logits are cos(x_t, x_t') / tau. Comparing the two rows shows that raw dot
    products favour high-norm frames (onset, burst), one reason why learned
    projections W_q, W_k are needed."""
    n = len(idx_show)
    fig, axes = plt.subplots(3, n, figsize=(3.0 * n, 8.2), sharex="col", layout="constrained",
                             gridspec_kw=dict(height_ratios=[1, 1.5, 1.5]))
    for c, i in enumerate(idx_show):
        Xn = std_feats[i]                                    # (T, 80)
        _, A_dot = scaled_dot_product_attention(Xn, Xn, Xn)  # softmax(X X^T / sqrt(80))
        U = Xn / (np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-8) / np.sqrt(tau)
        _, A_cos = scaled_dot_product_attention(U, U, Xn, scale=False)  # softmax(cos / tau)
        _spec(axes[0, c], raw[i], f"'{WORDS[LABELS[i]]}'")
        im = _attn(axes[1, c], A_dot, len(Xn), xlabel=False)
        _attn(axes[2, c], A_cos, len(Xn))
        if c:
            for r in range(3):
                axes[r, c].set_ylabel("")
    axes[1, 0].set_title("scaled dot product, Q = K = V = X", loc="left")
    axes[2, 0].set_title(f"cosine similarity / {tau} (frames L2-normalised)", loc="left")
    fig.colorbar(im, ax=axes[1:, :].ravel().tolist(), fraction=0.02, pad=0.01, shrink=0.6,
                 label="attention weight")
    suffix = f" {data_note}" if data_note else ""
    fig.suptitle(f"Parameter-free self-attention on standardised log-mel frames ($d_k$ = 80).{suffix}",
                 x=0.01, ha="left", fontsize=9.5)
    fig.savefig(path)
    plt.close(fig)


@torch.no_grad()
def attention_of(model, x):
    model.eval()
    X = torch.from_numpy(x[None]); M = torch.ones(1, len(x), dtype=torch.bool)
    logp, w = model(X, M)
    sa = None if w["self_attn"] is None else w["self_attn"][0].numpy()   # (h, T, T)
    return logp[0].exp().numpy(), sa, w["pool"][0].numpy()


def fig_examples(model, raw, std_feats, idx_show, path, title, preds=None):
    n = len(idx_show)
    fig, axes = plt.subplots(3, n, figsize=(max(3.0 * n, 4.6), 7.0), sharex="col", layout="constrained",
                             gridspec_kw=dict(height_ratios=[1, 0.45, 1.5]), squeeze=False)
    for c, i in enumerate(idx_show):
        prob, sa, pool = attention_of(model, std_feats[i])
        T = len(pool); t = (np.arange(T) + 0.5) * FRAME_SEC
        head = f"'{WORDS[LABELS[i]]}'"
        if preds is not None:
            head = f"true '{WORDS[LABELS[i]]}', predicted '{WORDS[preds[i]]}'"
        _spec(axes[0, c], raw[i], head)
        ax = axes[1, c]
        ax.bar(t, pool, width=FRAME_SEC, color=ORANGE, linewidth=0)
        ax.set_ylabel("pool weight"); ax.set_ylim(0, max(pool.max() * 1.15, 1e-3))
        ax.text(0.98, 0.92, f"p = {prob.max():.2f}", transform=ax.transAxes, ha="right",
                va="top", fontsize=7.5, color=TEXT_2)
        im = _attn(axes[2, c], sa.mean(0), T)
        if c:
            for r in range(3):
                axes[r, c].set_ylabel("")
    fig.colorbar(im, ax=axes[2, :].tolist(), fraction=0.02, pad=0.01,
                 label="self-attention weight\n(mean over heads)")
    fig.suptitle(title.strip(), x=0.01, ha="left", fontsize=9.5)
    fig.savefig(path)
    plt.close(fig)


def fig_heads(model, raw, std_feats, i, path, data_note):
    prob, sa, pool = attention_of(model, std_feats[i])
    h = sa.shape[0]
    fig, axes = plt.subplots(1, h + 1, figsize=(2.8 * (h + 1), 3.2), layout="constrained")
    _spec(axes[0], raw[i], f"'{WORDS[LABELS[i]]}' log-mel")
    axes[0].set_xlabel("time (s)")
    for k in range(h):
        im = _attn(axes[k + 1], sa[k], sa.shape[1])
        axes[k + 1].set_title(f"head {k + 1}", loc="left")
        if k:
            axes[k + 1].set_ylabel("")
    fig.colorbar(im, ax=axes[1:].tolist(), fraction=0.02, pad=0.01, label="weight")
    suffix = f" {data_note}" if data_note else ""
    fig.suptitle(f"Per-head self-attention of the trained probe.{suffix}",
                 x=0.01, ha="left", fontsize=9.5)
    fig.savefig(path)
    plt.close(fig)


def class_profiles(model, raw, std_feats, idx, is_db=False, n_bins=40):
    """Per word: mean energy and pooling weight across normalised speech time.
    Pooling weight is expressed relative to uniform attention over the speech
    region (1.0 = average frame). Also returns attention-mass statistics."""
    grid = np.linspace(0, 1, n_bins)
    E = np.zeros((11, n_bins)); W = np.zeros((11, n_bins)); cnt = np.zeros(11)
    stats = {k: [] for k in ("mass_speech", "share_speech", "mass_peak", "share_peak")}
    for i in idx:
        _, _, pool = attention_of(model, std_feats[i])
        sp = _speech_region(raw[i], 30.0, is_db)              # within 30 dB of the peak
        pk = _speech_region(raw[i], 10.0, is_db)              # within 10 dB: vowel nucleus proxy
        stats["mass_speech"].append(pool[sp].sum()); stats["share_speech"].append(sp.mean())
        stats["mass_peak"].append(pool[pk].sum()); stats["share_peak"].append(pk.mean())
        s0, s1 = np.where(sp)[0][[0, -1]]
        seg = np.arange(s0, s1 + 1)
        u = (seg - s0) / max(s1 - s0, 1)
        e = _frame_energy_db(raw[i], is_db)[seg]
        c = LABELS[i]
        E[c] += np.interp(grid, u, e - e.max())
        W[c] += np.interp(grid, u, pool[seg] / max(pool[seg].sum(), 1e-12) * len(seg))
        cnt[c] += 1
    cnt = np.maximum(cnt, 1)[:, None]
    return E / cnt, W / cnt, {k: float(np.mean(v)) for k, v in stats.items()}


def fig_class_profiles(E, W, path, data_note):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    ext = [0, 1, 10.5, -0.5]
    im0 = axes[0].imshow(E, aspect="auto", cmap="gray_r", extent=ext, vmin=-30, vmax=0)
    axes[0].set_title("Frame energy (dB re. peak)", loc="left")
    im1 = axes[1].imshow(W, aspect="auto", cmap=ATTN_CMAP, extent=ext, vmin=0)
    axes[1].set_title("Attention-pooling weight (1 = uniform over speech)", loc="left")
    axes[0].set_yticks(range(11), WORDS)
    for ax in axes:
        ax.set_xlabel("normalised time within the speech region")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.02)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.02)
    suffix = f" {data_note}" if data_note else ""
    fig.suptitle(f"Where the trained probe attends, averaged per word over test utterances.{suffix}",
                 x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_curves(hist, path, data_note):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.9))
    ep = np.arange(1, len(hist["train_loss"]) + 1)
    for ax, key, lab in ((axes[0], "loss", "NLL loss"), (axes[1], "acc", "accuracy")):
        ax.plot(ep, hist[f"train_{key}"], color=SERIES[0], label="train")
        ax.plot(ep, hist[f"val_{key}"], color=SERIES[1], label="validation")
        ax.set_xlabel("epoch"); ax.set_title(lab, loc="left"); ax.grid(True, axis="y")
    axes[1].legend(loc="lower right")
    suffix = f" {data_note}" if data_note else ""
    fig.suptitle(f"Training curves, attention probe (sa_attnpool).{suffix}",
                 x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_confusion(y, p, path, data_note):
    C = np.zeros((11, 11), int)
    for a, b in zip(y, p):
        C[a, b] += 1
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(C, cmap=ATTN_CMAP)
    for a in range(11):
        for b in range(11):
            if C[a, b]:
                ax.text(b, a, C[a, b], ha="center", va="center", fontsize=7,
                        color="white" if C[a, b] > C.max() * 0.55 else TEXT)
    ax.set_xticks(range(11), WORDS, rotation=60); ax.set_yticks(range(11), WORDS)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    suffix = f" {data_note}" if data_note else ""
    ax.set_title(f"Test confusion matrix.{suffix}", loc="left", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="count")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# =============================================================================
def main():
    global LABELS
    ap = argparse.ArgumentParser(description="Part 4.3 attention visualisation")
    ap.add_argument("--prepared-dir", type=str, default=None,
                    help="Part 2 prepared dataset folder (train/validation/test .npz + normalisation.npz)")
    ap.add_argument("--data-dir", type=str, default=None, help="folder of raw .wav utterances")
    ap.add_argument("--synthetic", action="store_true", help="use stand-in synthetic hVd data")
    ap.add_argument("--speaker-regex", type=str, default=None)
    ap.add_argument("--out", type=str, default="outputs")
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--pos-enc", action="store_true", help="add sinusoidal positional encoding")
    ap.add_argument("--seed", type=int, default=30)
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--ablation-seeds", type=int, nargs="+", default=[30, 31, 32])
    ap.add_argument("--show", nargs="+", default=["heed", "had", "hoard", "who'd"],
                    help="words whose test utterances are plotted")
    args = ap.parse_args()

    here = Path(__file__).parent
    out = here / args.out
    out.mkdir(exist_ok=True)
    logf = open(out / "run_log.txt", "w", encoding="utf-8")

    def log(*a):
        s = " ".join(str(x) for x in a); print(s); logf.write(s + "\n"); logf.flush()

    if args.prepared_dir is not None:
        prepared_dir = Path(args.prepared_dir)
        raw, feats, LABELS, split = load_prepared_dataset(prepared_dir)
        tr, va, te = split
        is_db = True
        note = ""
        prefix = ""
        feat_desc = "log-mel dB (Part 2 prepared, standardised with train stats)"
        log(f"data: {len(raw)} utterances from {prepared_dir} (Part 2 speaker-independent splits); "
            f"train/val/test = {len(tr)}/{len(va)}/{len(te)}; "
            f"frames per utterance {min(map(len, raw))}-{max(map(len, raw))}")
    else:
        is_db = False
        feat_desc = "natural log power"
        if args.synthetic:
            data_dir = here / "synthetic_hvd"
            if not data_dir.exists():
                import subprocess, sys
                subprocess.run([sys.executable, str(here / "synth_hvd.py"), "--out", str(data_dir)], check=True)
            args.speaker_regex = args.speaker_regex or r"spk(\d+)"
            note = "[SYNTHETIC STAND-IN DATA, not coursework results]"
            prefix = "synthetic_"
        else:
            if args.data_dir is None:
                default_prep = here.parent / "data_prep" / "prepared"
                if (default_prep / "train.npz").exists():
                    raw, feats, LABELS, split = load_prepared_dataset(default_prep)
                    tr, va, te = split
                    is_db = True
                    note = ""
                    prefix = ""
                    feat_desc = "log-mel dB (Part 2 prepared, standardised with train stats)"
                    log(f"data: {len(raw)} utterances from {default_prep} (Part 2 speaker-independent splits); "
                        f"train/val/test = {len(tr)}/{len(va)}/{len(te)}; "
                        f"frames per utterance {min(map(len, raw))}-{max(map(len, raw))}")
                else:
                    ap.error("give --prepared-dir PATH, --data-dir PATH, or --synthetic")
            if not is_db:
                data_dir = Path(args.data_dir)
                note = ""
                prefix = ""
        if not is_db:
            data = load_dataset(data_dir, args.speaker_regex, cache=out / f"{prefix}features_cache.npz")
            raw, LABELS = data["feats"], np.asarray(data["labels"])
            split = split_indices(LABELS, data["speakers"], seed=args.seed)
            tr, va, te = split
            log(f"data: {len(raw)} utterances from {data_dir}; split train/val/test = "
                f"{len(tr)}/{len(va)}/{len(te)}; frames per utterance {min(map(len, raw))}-{max(map(len, raw))}")
            n_spk = len({s for s in data["speakers"] if s is not None})
            log(f"speakers: {n_spk if n_spk else 'unknown (random split)'}")
            # per-mel-bin standardisation, statistics from the training set only
            allf = np.concatenate([raw[i] for i in tr])
            mean, std = allf.mean(0), allf.std(0) + 1e-5
            feats = standardise(raw, mean, std)

    rng = np.random.default_rng(args.seed)
    idx_show = []
    for w in args.show:
        target = w.replace("'", "").lower()
        cand = [i for i in te if WORDS[LABELS[i]].replace("'", "").lower() == target]
        if cand:
            idx_show.append(int(rng.choice(cand)))

    # ---- View A: parameter-free
    fig_parameter_free(raw, feats, idx_show, out / f"{prefix}fig_A_parameter_free_attention.png", note)

    # ---- View B: trained probe (+ optional ablation)
    results = []
    log("\ntraining attention probe(s):")
    model, hist, res, tpred = train("sa_attnpool", args.seed, feats, LABELS, split, args, log)
    results.append(res)
    if args.ablation:
        for v in ("ffn_meanpool", "sa_meanpool", "sa_attnpool"):
            for s in args.ablation_seeds:
                if v == "sa_attnpool" and s == args.seed:
                    continue
                results.append(train(v, s, feats, LABELS, split, args, log)[2])
        log("\nablation summary (val / test accuracy, mean +- std over seeds):")
        for v in ("ffn_meanpool", "sa_meanpool", "sa_attnpool"):
            vaccs = [r["val_acc"] for r in results if r["variant"] == v]
            taccs = [r["test_acc"] for r in results if r["variant"] == v]
            p = [r["params"] for r in results if r["variant"] == v][0]
            log(f"  {v:13s} params {p:6d}  val acc {np.mean(vaccs):.3f} +- {np.std(vaccs):.3f}  "
                f"test acc {np.mean(taccs):.3f} +- {np.std(taccs):.3f}  (n={len(taccs)})")

    fig_curves(hist, out / f"{prefix}fig_B_training_curves.png", note)
    fig_examples(model, raw, feats, idx_show, out / f"{prefix}fig_B_trained_attention_examples.png",
                 f"Trained probe: log-mel, attention-pooling weights, head-averaged self-attention. {note}")
    fig_heads(model, raw, feats, idx_show[0], out / f"{prefix}fig_B_per_head.png", note)
    E, W, mass = class_profiles(model, raw, feats, te, is_db=is_db)
    fig_class_profiles(E, W, out / f"{prefix}fig_B_class_profiles.png", note)
    fig_confusion(LABELS[te], tpred, out / f"{prefix}fig_B_confusion.png", note)

    # Select up to 4 failure cases, preferring distinct true word classes
    wrong = [int(te[k]) for k in np.where(tpred != LABELS[te])[0]]
    pred_of = {int(te[k]): int(tpred[k]) for k in range(len(te))}
    if wrong:
        seen, picked = set(), []
        for idx_w in wrong:
            lbl = int(LABELS[idx_w])
            if lbl not in seen:
                picked.append(idx_w); seen.add(lbl)
            if len(picked) == 4:
                break
        if len(picked) < 4:
            picked += [idx_w for idx_w in wrong if idx_w not in picked][: 4 - len(picked)]
        fig_examples(model, raw, feats, picked, out / f"{prefix}fig_B_failure_cases.png",
                     f"Failure cases (misclassified test utterances). {note}", preds=pred_of)

    log(f"\nattention mass, test set (mean per utterance):")
    log(f"  speech region (within 30 dB of peak): {mass['mass_speech']:.3f} of the weight "
        f"on {mass['share_speech']:.3f} of the frames")
    log(f"  high-energy core (within 10 dB of peak, vowel proxy): {mass['mass_peak']:.3f} of the "
        f"weight on {mass['share_peak']:.3f} of the frames")
    log(f"  misclassified test utterances: {len(wrong)} / {len(te)}")

    meta = dict(
        note=note or "Part 2 prepared speaker-independent hVd dataset (data_prep/prepared)",
        environment=dict(python=platform.python_version(), numpy=np.__version__,
                         torch=torch.__version__, platform=platform.platform()),
        args=vars(args), features=dict(sr=SR, n_mels=80, win_ms=25, hop_ms=10, log=feat_desc),
        split_sizes=dict(train=len(tr), val=len(va), test=len(te)), results=results,
        attention_mass=mass, n_misclassified=len(wrong), history=hist)
    (out / f"{prefix}metrics.json").write_text(json.dumps(meta, indent=2, default=str))
    log(f"\nfigures and {prefix}metrics.json written to {out}/")


if __name__ == "__main__":
    main()
