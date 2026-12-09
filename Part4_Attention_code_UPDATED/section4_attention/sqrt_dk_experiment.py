"""
sqrt_dk_experiment.py
Discussion question: how does the 1/sqrt(d_k) factor prevent vanishing
gradients in the softmax?

Argument (checked numerically below)
  If the components of q and k are independent with mean 0 and variance 1,
  s = q . k = sum_{i=1..d_k} q_i k_i has mean 0 and variance d_k, so its
  standard deviation grows like sqrt(d_k). Large logits push the softmax
  towards a one-hot vector p. The softmax Jacobian is
        dp_i / ds_j = p_i (delta_ij - p_j),
  which tends to the zero matrix as p becomes one-hot, so almost no gradient
  reaches Q and K (vanishing gradient) and the attention pattern freezes.
  Dividing by sqrt(d_k) keeps Var(s) = 1 for every d_k, the softmax stays in
  its sensitive range, and gradients keep a useful size.

Measured for d_k = 2 ... 512 (T = 32 frames, 300 random trials each):
  (1) std of the logits
  (2) normalised entropy of each attention row (1 = uniform, 0 = one-hot)
  (3) median Frobenius norm of the softmax Jacobian ||diag(p) - p p^T||_F
  (4) share of rows whose Jacobian norm is below 0.01 (gradient has vanished)
Run:  python sqrt_dk_experiment.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from attention import softmax_torch
from plotstyle import BLUE, ORANGE, TEXT_2, plt

OUT = Path(__file__).with_name("outputs")
OUT.mkdir(exist_ok=True)
SEED, T, TRIALS = 0, 32, 300
DKS = [2, 4, 8, 16, 32, 64, 128, 256, 512]


def softmax_jacobian_norm(p: torch.Tensor) -> torch.Tensor:
    """Frobenius norm of J = diag(p) - p p^T for every attention row.
    ||J||_F^2 = sum_i p_i^2 - 2 sum_i p_i^3 + (sum_i p_i^2)^2
    Every gradient reaching the logits is J^T (dL/dp), so ||J|| -> 0 means no gradient."""
    p2 = (p ** 2).sum(-1)
    return (p2 - 2 * (p ** 3).sum(-1) + p2 ** 2).clamp_min(0).sqrt()


def measure(d_k: int, scale: bool, g: torch.Generator):
    q = torch.randn(TRIALS, T, d_k, generator=g, dtype=torch.float64)
    k = torch.randn(TRIALS, T, d_k, generator=g, dtype=torch.float64)
    s = q @ k.transpose(-2, -1)                      # (TRIALS, T, T) logits
    if scale:
        s = s / math.sqrt(d_k)
    p = softmax_torch(s, dim=-1)
    ent = -(p * torch.log(p.clamp_min(1e-300))).sum(-1) / math.log(T)
    J = softmax_jacobian_norm(p)
    return dict(logit_std=s.std().item(),
                entropy=ent.mean().item(),
                max_weight=p.amax(-1).mean().item(),
                frac_saturated=(p.amax(-1) > 0.99).double().mean().item(),
                jac_median=J.median().item(),
                jac_p10=J.quantile(0.10).item(),
                frac_vanished=(J < 1e-2).double().mean().item())


def main():
    g = torch.Generator().manual_seed(SEED)
    keys = ["logit_std", "entropy", "max_weight", "frac_saturated", "jac_median", "jac_p10",
            "frac_vanished"]
    res = {mode: {k: [] for k in keys} for mode in ("unscaled", "scaled")}
    for d_k in DKS:
        for mode in ("unscaled", "scaled"):
            m = measure(d_k, mode == "scaled", g)
            for key, val in m.items():
                res[mode][key].append(val)
    # table
    lines = ["d_k | logit std (unsc / sc) | row entropy (unsc / sc) | rows with max p>0.99, % "
             "(unsc / sc) | median ||J||_F (unsc / sc) | rows with ||J||_F<0.01, % (unsc / sc)"]
    for i, d in enumerate(DKS):
        u, s = {k: v[i] for k, v in res["unscaled"].items()}, {k: v[i] for k, v in res["scaled"].items()}
        lines.append(f"{d:4d} | {u['logit_std']:7.2f} / {s['logit_std']:5.2f} | "
                     f"{u['entropy']:5.3f} / {s['entropy']:5.3f} | "
                     f"{100 * u['frac_saturated']:5.1f} / {100 * s['frac_saturated']:4.1f} | "
                     f"{u['jac_median']:.2e} / {s['jac_median']:.2e} | "
                     f"{100 * u['frac_vanished']:5.1f} / {100 * s['frac_vanished']:4.1f}")
    table = "\n".join(lines)
    print(table)
    (OUT / "sqrt_dk_table.txt").write_text(table + "\n", encoding="utf-8")
    (OUT / "sqrt_dk_results.json").write_text(json.dumps(dict(d_k=DKS, T=T, trials=TRIALS,
                                                              seed=SEED, **res), indent=2))

    # figure: 4 small multiples, shared x axis, one measure per panel
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9))
    panels = [("logit_std", "std of logits $s$", True),
              ("entropy", "attention row entropy\n(1 = uniform, 0 = one-hot)", False),
              ("jac_median", "softmax Jacobian size, median row\n$\\|\\mathrm{diag}(p) - pp^T\\|_F$", True),
              ("frac_vanished", "share of rows with\nvanished gradient ($\\|J\\|_F < 0.01$)", False)]
    for ax, (key, title, logy) in zip(axes, panels):
        for mode, c in (("unscaled", ORANGE), ("scaled", BLUE)):
            ax.plot(DKS, res[mode][key], "-o", color=c, ms=4, label=f"{mode}")
        ax.set_xscale("log", base=2)
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("$d_k$")
        ax.set_title(title, loc="left", fontsize=9)
        ax.grid(True, axis="y")
    # direct labels at the line ends on the first panel, legend on the rest
    a0 = axes[0]
    a0.annotate("no scaling", (DKS[-1], res["unscaled"]["logit_std"][-1]), xytext=(-4, 6),
                textcoords="offset points", ha="right", color=TEXT_2, fontsize=8)
    a0.annotate("$/\\sqrt{d_k}$", (DKS[-1], res["scaled"]["logit_std"][-1]), xytext=(-4, 6),
                textcoords="offset points", ha="right", color=TEXT_2, fontsize=8)
    axes[1].legend(["QK$^T$ (no scaling)", "QK$^T/\\sqrt{d_k}$"], loc="center right", fontsize=8)
    fig.suptitle(f"Effect of the $1/\\sqrt{{d_k}}$ factor (random unit-variance q, k; T = {T}; "
                 f"{TRIALS} trials per point; seed {SEED})", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_sqrt_dk.png")
    print(f"saved {OUT / 'fig_sqrt_dk.png'}")


if __name__ == "__main__":
    main()
