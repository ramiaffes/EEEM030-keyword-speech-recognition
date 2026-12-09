"""
Visualises learned word embeddings (PCA & t-SNE) for the Part 5 SpeechTransformer
and compares them side-by-side against the Part 3 FFN penultimate layer.

Usage:
    python visualise_embeddings.py
    python visualise_embeddings.py --ckpt runs/main/seed30/best.pt
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from model import SpeechTransformer
from train import DATA, load_split, trim, utterance_norm

HERE = Path(__file__).resolve().parent
DEFAULT_FFN_REL = Path("ffn_backprop/experiment_outputs/checkpoints/Combined_best.npz")


def load_class_names(data_dir: Path, n_classes: int = 11) -> list[str]:
    p = data_dir / "labels.json"
    if not p.exists():
        return [f"word_{i}" for i in range(n_classes)]
    obj = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(obj, list):
        return obj
    if str(next(iter(obj.keys()))).isdigit():
        return [obj[str(i)] for i in range(len(obj))]
    return [k for k, _ in sorted(obj.items(), key=lambda kv: kv[1])]


@torch.no_grad()
def extract_transformer_embeddings(ckpt_path: Path, X: torch.Tensor, L: torch.Tensor, batch: int = 64):
    model = SpeechTransformer()
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model.eval()
    embs, logits = [], []
    hook = model.head.register_forward_pre_hook(
        lambda _m, inp: embs.append(inp[0].detach().cpu().numpy())
    )
    for i in range(0, len(L), batch):
        xb, lb = trim(X[i:i + batch], L[i:i + batch]), L[i:i + batch]
        logits.append(model(xb, lb).cpu().numpy())
    hook.remove()
    return np.concatenate(embs, axis=0), np.concatenate(logits, axis=0)


def load_ffn_npz(ffn_path: str | None):
    candidates = [Path(ffn_path)] if ffn_path else [HERE.parent / DEFAULT_FFN_REL]
    for p in candidates:
        if not p.exists():
            continue
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p, "r") as zf:
                matches = [n for n in zf.namelist() if n.endswith(DEFAULT_FFN_REL.as_posix())]
                if matches:
                    return np.load(io.BytesIO(zf.read(matches[0])), allow_pickle=False)
        else:
            return np.load(p, allow_pickle=False)
    return None


def extract_ffn_embeddings(npz_obj, X_pooled: np.ndarray):
    keys = list(npz_obj.files)
    if "W1" in keys:
        W1, b1 = npz_obj["W1"], npz_obj["b1"]
        W2, b2 = npz_obj["W2"], npz_obj["b2"]
        W3, b3 = npz_obj["W3"], npz_obj["b3"]
    else:
        w_keys = sorted(k for k in keys if "weight" in k.lower() or k.startswith("W"))
        b_keys = sorted(k for k in keys if "bias" in k.lower() or k.startswith("b"))
        W1, W2, W3 = npz_obj[w_keys[0]], npz_obj[w_keys[1]], npz_obj[w_keys[2]]
        b1, b2, b3 = npz_obj[b_keys[0]], npz_obj[b_keys[1]], npz_obj[b_keys[2]]

    def linear(h, W, b):
        return (h @ W.T + b) if W.shape[1] == h.shape[1] else (h @ W + b)

    h1 = np.maximum(0.0, linear(X_pooled, W1, b1))
    h2 = np.maximum(0.0, linear(h1, W2, b2))
    return h2, linear(h2, W3, b3)


def project_2d(E_val: np.ndarray, E_test: np.ndarray, seed: int = 30):
    E_all = StandardScaler().fit_transform(np.vstack([E_val, E_test]))
    pca = PCA(n_components=2, random_state=seed)
    Z_pca = pca.fit_transform(E_all)
    perp = min(30, max(5, (len(E_all) - 1) // 4))
    Z_tsne = TSNE(
        n_components=2, perplexity=perp, init="pca",
        learning_rate="auto", random_state=seed,
    ).fit_transform(E_all)
    n_val = len(E_val)
    return (Z_pca[:n_val], Z_pca[n_val:], pca.explained_variance_ratio_), (Z_tsne[:n_val], Z_tsne[n_val:])


def mean_centroid_shift(Ev: np.ndarray, Et: np.ndarray, yv: np.ndarray, yt: np.ndarray, n_classes: int) -> float:
    sc = StandardScaler().fit(np.vstack([Ev, Et]))
    Zv, Zt = sc.transform(Ev), sc.transform(Et)
    return float(np.mean([
        np.linalg.norm(Zv[yv == c].mean(0) - Zt[yt == c].mean(0))
        for c in range(n_classes)
    ]))


def plot_panel(ax, Z_val, y_val, Z_test, y_test, class_names, title, xlabel, ylabel):
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i) for i in [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1][:len(class_names)]]
    for c, name in enumerate(class_names):
        mv, mt = (y_val == c), (y_test == c)
        ax.scatter(Z_val[mv, 0], Z_val[mv, 1], color=colors[c], marker="o", s=34,
                   alpha=0.85, edgecolors="white", linewidths=0.4, zorder=3)
        ax.scatter(Z_test[mt, 0], Z_test[mt, 1], color=colors[c], marker="^", s=32,
                   alpha=0.65, edgecolors="black", linewidths=0.35, zorder=2)
        if mv.any():
            cx, cy = Z_val[mv, 0].mean(), Z_val[mv, 1].mean()
            ax.text(
                cx, cy, name, fontsize=8.5, fontweight="bold", ha="center", va="center",
                color="black", zorder=5,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=colors[c], alpha=0.82, lw=1.0),
            )
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def add_shared_legend(fig, class_names):
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i) for i in [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1][:len(class_names)]]
    handles = [
        Line2D([0], [0], marker="o", color="w", label="Validation",
               markerfacecolor="gray", markeredgecolor="white", markersize=7),
        Line2D([0], [0], marker="^", color="w", label="Test (unseen speakers)",
               markerfacecolor="gray", markeredgecolor="black", markersize=7),
        *[Line2D([0], [0], marker="s", color="w", label=n, markerfacecolor=colors[i], markersize=7)
          for i, n in enumerate(class_names)],
    ]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=True,
               fontsize=8.5, bbox_to_anchor=(0.5, -0.02))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=None, help="Path to SpeechTransformer best.pt")
    ap.add_argument("--ffn-ckpt", type=str, default=None, help="Path to Part 3 Combined_best.npz (or repo zip)")
    ap.add_argument("--data-dir", type=Path, default=None, help="Prepared dataset directory")
    ap.add_argument("--out-dir", type=Path, default=HERE / "runs")
    ap.add_argument("--seed", type=int, default=30)
    args = ap.parse_args()

    ckpt = args.ckpt
    if ckpt is None:
        for cand in (HERE / "runs10/vtlp_mixup/seed30/best.pt", HERE / "runs/main/seed30/best.pt"):
            if cand.exists():
                ckpt = cand
                break
    assert ckpt is not None and ckpt.exists(), "No Transformer best.pt checkpoint found; pass --ckpt or run train.py first."

    data_dir = args.data_dir or next((d for d in (Path(DATA), HERE / "data") if (d / "validation.npz").exists()), Path(DATA))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    class_names = load_class_names(data_dir)

    Xva, Lva, yva_t = load_split(data_dir, "validation")
    Xte, Lte, yte_t = load_split(data_dir, "test")
    Xva = utterance_norm(Xva, Lva, "level")
    Xte = utterance_norm(Xte, Lte, "level")
    y_val, y_test = yva_t.numpy(), yte_t.numpy()

    E_tr_v, log_tr_v = extract_transformer_embeddings(ckpt, Xva, Lva)
    E_tr_t, log_tr_t = extract_transformer_embeddings(ckpt, Xte, Lte)
    tr_stats = dict(
        checkpoint=str(ckpt.relative_to(HERE)) if ckpt.is_relative_to(HERE) else ckpt.name,
        val_acc=float((log_tr_v.argmax(1) == y_val).mean()),
        test_acc=float((log_tr_t.argmax(1) == y_test).mean()),
        silhouette_val=float(silhouette_score(StandardScaler().fit_transform(E_tr_v), y_val)),
        silhouette_test=float(silhouette_score(StandardScaler().fit_transform(E_tr_t), y_test)),
        val_to_test_centroid_shift=mean_centroid_shift(E_tr_v, E_tr_t, y_val, y_test, len(class_names)),
    )

    (tr_pca_v, tr_pca_t, tr_var), (tr_tsne_v, tr_tsne_t) = project_2d(E_tr_v, E_tr_t, seed=args.seed)

    fig1, axes1 = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=200)
    plot_panel(
        axes1[0], tr_pca_v, y_val, tr_pca_t, y_test, class_names,
        f"SpeechTransformer 64-D Embeddings — PCA\n(Val {tr_stats['val_acc']:.1%}, Test {tr_stats['test_acc']:.1%})",
        f"PC1 ({tr_var[0]*100:.1f}% variance)", f"PC2 ({tr_var[1]*100:.1f}% variance)",
    )
    plot_panel(
        axes1[1], tr_tsne_v, y_val, tr_tsne_t, y_test, class_names,
        f"SpeechTransformer 64-D Embeddings — t-SNE\n(Silhouette: Val {tr_stats['silhouette_val']:.2f}, Test {tr_stats['silhouette_test']:.2f})",
        "t-SNE dim 1", "t-SNE dim 2",
    )
    add_shared_legend(fig1, class_names)
    fig1.tight_layout(rect=[0, 0.08, 1, 1])
    p1 = args.out_dir / "embeddings_transformer.png"
    fig1.savefig(p1, dpi=220, bbox_inches="tight")
    plt.close(fig1)

    summary = {"transformer": tr_stats}
    ffn_npz = load_ffn_npz(args.ffn_ckpt)
    if ffn_npz is not None:
        with np.load(data_dir / "validation.npz", allow_pickle=False) as d:
            Xva_pool = d["pooled"].astype(np.float32)
        with np.load(data_dir / "test.npz", allow_pickle=False) as d:
            Xte_pool = d["pooled"].astype(np.float32)
        E_ffn_v, log_ffn_v = extract_ffn_embeddings(ffn_npz, Xva_pool)
        E_ffn_t, log_ffn_t = extract_ffn_embeddings(ffn_npz, Xte_pool)
        ffn_stats = dict(
            val_acc=float((log_ffn_v.argmax(1) == y_val).mean()),
            test_acc=float((log_ffn_t.argmax(1) == y_test).mean()),
            silhouette_val=float(silhouette_score(StandardScaler().fit_transform(E_ffn_v), y_val)),
            silhouette_test=float(silhouette_score(StandardScaler().fit_transform(E_ffn_t), y_test)),
            val_to_test_centroid_shift=mean_centroid_shift(E_ffn_v, E_ffn_t, y_val, y_test, len(class_names)),
        )
        summary["ffn_part3"] = ffn_stats
        _, (ffn_tsne_v, ffn_tsne_t) = project_2d(E_ffn_v, E_ffn_t, seed=args.seed)

        fig2, axes2 = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=200)
        plot_panel(
            axes2[0], ffn_tsne_v, y_val, ffn_tsne_t, y_test, class_names,
            (f"Part 3 FFN — Penultimate 128-D (t-SNE)\n"
             f"Val {ffn_stats['val_acc']:.1%} / Test {ffn_stats['test_acc']:.1%} | "
             f"Sil: {ffn_stats['silhouette_val']:.2f} / {ffn_stats['silhouette_test']:.2f}"),
            "t-SNE dim 1", "t-SNE dim 2",
        )
        plot_panel(
            axes2[1], tr_tsne_v, y_val, tr_tsne_t, y_test, class_names,
            (f"Part 5 SpeechTransformer — Pooled 64-D (t-SNE)\n"
             f"Val {tr_stats['val_acc']:.1%} / Test {tr_stats['test_acc']:.1%} | "
             f"Sil: {tr_stats['silhouette_val']:.2f} / {tr_stats['silhouette_test']:.2f}"),
            "t-SNE dim 1", "t-SNE dim 2",
        )
        add_shared_legend(fig2, class_names)
        fig2.tight_layout(rect=[0, 0.08, 1, 1])
        p2 = args.out_dir / "embeddings_ffn_vs_transformer.png"
        fig2.savefig(p2, dpi=220, bbox_inches="tight")
        plt.close(fig2)
    else:
        print("Note: Part 3 FFN checkpoint not found; generated Transformer plot only (pass --ffn-ckpt to add comparison).")

    (args.out_dir / "embeddings_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()