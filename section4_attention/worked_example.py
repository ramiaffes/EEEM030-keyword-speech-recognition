"""
worked_example.py
Part 4.4: worked example on a 6-frame toy sequence, plus correctness checks.

Run:  python worked_example.py          (writes outputs/worked_example.txt and a figure)

1. Toy "spectrogram": 6 frames x 4 coarse band energies (standardised), shaped
   like an hVd token: silence, /h/, vowel, vowel, vowel->/d/ glide, /d/ burst.
2. Hand-friendly projections W_q, W_k, W_v (entries in {-1, -0.5, 0, 0.5, 1}),
   d_k = 4 so sqrt(d_k) = 2.
3. Every intermediate (Q, K, V, QK^T, scaled scores, exp, row sums, weights,
   output) is printed, and one entry is expanded term by term as you would
   write it by hand.
4. The same numbers are computed four ways and compared:
      (a) scalar for-loops (the "by hand" version, no matrix ops)
      (b) our vectorised NumPy scaled_dot_product_attention
      (c) our PyTorch scaled_dot_product_attention_torch
      (d) reference: torch.nn.functional.scaled_dot_product_attention
5. Multi-head attention (2 heads) is checked against torch.nn.MultiheadAttention
   with identical weights, padding masks are checked, and autograd gradients of
   our implementation are checked against finite differences (gradcheck).
The reference implementations are used only for verification.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from attention import (MultiHeadAttentionNP, MultiHeadSelfAttention, lengths_to_key_mask,
                       scaled_dot_product_attention, scaled_dot_product_attention_torch, softmax)

OUT = Path(__file__).with_name("outputs")
OUT.mkdir(exist_ok=True)
np.set_printoptions(precision=3, suppress=True, linewidth=110)
torch.set_default_dtype(torch.float64)


class Tee:
    """Print to the console and to a log file at the same time."""
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s); self.f.write(s + "\n")


log = Tee(OUT / "worked_example.txt")
FRAMES = ["sil", "/h/", "V1", "V2", "V->d", "burst"]

# ---------------------------------------------------------------- 1. toy data
#                low   low-mid  high-mid  high   (standardised log band energy)
X = np.array([[-1.0,  -1.0,   -1.0,   -1.0],   # silence
              [-0.5,   0.0,    0.5,    0.5],   # /h/ aspiration (flat, some high)
              [ 1.5,   1.0,    0.0,   -0.5],   # vowel
              [ 1.5,   1.0,    0.5,   -0.5],   # vowel
              [ 1.0,   1.0,    0.5,    0.0],   # vowel gliding to /d/
              [-0.5,   0.0,    1.0,    1.5]])  # /d/ release burst (high bands)
T, D = X.shape

W_q = np.array([[1.0, 0.0, 0.5, 0.0],
                [0.5, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.5],
                [0.0, -0.5, 0.0, 1.0]])
W_k = np.array([[1.0, 0.5, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.5, 1.0]])
W_v = np.array([[1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.5, 0.5],
                [0.0, 0.0, 0.5, -0.5]])
d_k = W_q.shape[1]

log("=" * 78)
log("PART 4.4  WORKED EXAMPLE: scaled dot-product attention on a 6-frame toy sequence")
log("=" * 78)
log(f"X (T={T} frames x D={D} features), rows =", FRAMES)
log(X)
log("\nW_q =\n", W_q, "\nW_k =\n", W_k, "\nW_v =\n", W_v)

# ------------------------------------------------- 2. step-by-step computation
Q, K, V = X @ W_q, X @ W_k, X @ W_v
log("\nStep 1: projections   Q = X W_q,  K = X W_k,  V = X W_v   (each 6 x 4)")
log("Q =\n", Q, "\nK =\n", K, "\nV =\n", V)

S = Q @ K.T
log("\nStep 2: raw scores  S = Q K^T  (6 x 6, row = query frame, column = key frame)")
log(S)
i, j = 2, 3
terms = " + ".join(f"({Q[i, c]:.2f})({K[j, c]:.2f})" for c in range(d_k))
log(f"   e.g. S[{FRAMES[i]},{FRAMES[j]}] = q_{i} . k_{j} = {terms} = {S[i, j]:.3f}")

S_scaled = S / math.sqrt(d_k)
log(f"\nStep 3: scale by sqrt(d_k) = sqrt({d_k}) = {math.sqrt(d_k):.0f}")
log(S_scaled)

S_shift = S_scaled - S_scaled.max(axis=1, keepdims=True)
E = np.exp(S_shift)
row_sum = E.sum(axis=1, keepdims=True)
A = E / row_sum
log("\nStep 4: softmax along each row. Subtract the row max (stability), exp, normalise")
log("exp(S_scaled - rowmax) =\n", E)
log("row sums =", row_sum.ravel())
log("attention weights A =\n", A)
log("check: rows of A sum to", A.sum(axis=1))
log(f"   e.g. row {FRAMES[i]}: A[{i},:] = exp(row) / {row_sum[i, 0]:.3f} = {A[i]}")

Y = A @ V
log("\nStep 5: output  Y = A V  (each output frame is a weighted mix of value vectors)")
log(Y)
log(f"   e.g. Y[{FRAMES[i]}] = " + " + ".join(f"{A[i, t]:.3f} v_{t}" for t in range(T)))

log("\nReading the weights: each query frame puts most weight on")
for t in range(T):
    top = np.argsort(-A[t])[:2]
    log(f"   {FRAMES[t]:>6s} -> {FRAMES[top[0]]} ({A[t, top[0]]:.2f}), "
        f"{FRAMES[top[1]]} ({A[t, top[1]]:.2f})")


# ------------------------------------------------- 3. four-way verification
def attention_by_loops(Q, K, V):
    """Version (a): explicit scalar loops, no matrix multiplication at all."""
    Tq, dk = len(Q), len(Q[0])
    Tk, dv = len(V), len(V[0])
    W = [[0.0] * Tk for _ in range(Tq)]
    out = [[0.0] * dv for _ in range(Tq)]
    for a in range(Tq):
        s = [sum(Q[a][c] * K[b][c] for c in range(dk)) / math.sqrt(dk) for b in range(Tk)]
        m = max(s)
        e = [math.exp(x - m) for x in s]
        z = sum(e)
        for b in range(Tk):
            W[a][b] = e[b] / z
        for c in range(dv):
            out[a][c] = sum(W[a][b] * V[b][c] for b in range(Tk))
    return np.array(out), np.array(W)


Ya, Aa = attention_by_loops(Q.tolist(), K.tolist(), V.tolist())
Yb, Ab = scaled_dot_product_attention(Q, K, V)
Qt, Kt, Vt = (torch.tensor(m) for m in (Q, K, V))
Yc, Ac = scaled_dot_product_attention_torch(Qt, Kt, Vt)
Yd = F.scaled_dot_product_attention(Qt[None], Kt[None], Vt[None])[0]   # reference

log("\n" + "=" * 78)
log("VERIFICATION 1: single-head attention computed four ways (float64)")
rows = [("(a) scalar loops", Ya, Aa), ("(b) NumPy vectorised", Yb, Ab),
        ("(c) PyTorch from scratch", Yc.numpy(), Ac.numpy()),
        ("(d) F.scaled_dot_product_attention", Yd.numpy(), None)]
for name, Yx, Ax in rows:
    dY = np.abs(Yx - Y).max()
    dA = f"{np.abs(Ax - A).max():.2e}" if Ax is not None else "n/a (weights not returned)"
    log(f"   {name:36s} max|dY| = {dY:.2e}   max|dA| = {dA}")
    assert dY < 1e-12 and (Ax is None or np.abs(Ax - A).max() < 1e-12)

# ------------------------------------------------- 4. multi-head vs reference
log("\nVERIFICATION 2: multi-head attention (D=4, h=2, d_k=2) vs torch.nn.MultiheadAttention")
mha_np = MultiHeadAttentionNP(d_model=4, n_heads=2, rng=np.random.default_rng(42))
mha_np.b_q[:] = 0.1; mha_np.b_k[:] = -0.2; mha_np.b_v[:] = 0.05; mha_np.b_o[:] = 0.3
Y_np, A_np = mha_np(X[None])
ours = MultiHeadSelfAttention(4, 2).double().load_from_numpy(mha_np)
Y_ours, A_ours = ours(torch.tensor(X[None]))
ref = torch.nn.MultiheadAttention(4, 2, batch_first=True).double()
with torch.no_grad():
    ref.in_proj_weight.copy_(torch.tensor(np.concatenate([mha_np.W_q.T, mha_np.W_k.T, mha_np.W_v.T])))
    ref.in_proj_bias.copy_(torch.tensor(np.concatenate([mha_np.b_q, mha_np.b_k, mha_np.b_v])))
    ref.out_proj.weight.copy_(torch.tensor(mha_np.W_o.T))
    ref.out_proj.bias.copy_(torch.tensor(mha_np.b_o))
xt = torch.tensor(X[None])
Y_ref, A_ref = ref(xt, xt, xt, need_weights=True, average_attn_weights=False)
for name, Yx, Ax in [("NumPy MHA", Y_np, A_np), ("PyTorch MHA (ours)", Y_ours.detach().numpy(),
                                                  A_ours.detach().numpy())]:
    dY = np.abs(Yx - Y_ref.detach().numpy()).max()
    dA = np.abs(Ax - A_ref.detach().numpy()).max()
    log(f"   {name:36s} max|dY| = {dY:.2e}   max|dA| = {dA:.2e}")
    assert dY < 1e-12 and dA < 1e-12
log(f"   head 1 weights:\n{A_np[0, 0]}\n   head 2 weights:\n{A_np[0, 1]}")
log(f"   parameters: {mha_np.n_params()} (= 4 x (D*D + D) with D = 4)")

# ------------------------------------------------- 5. padding mask
log("\nVERIFICATION 3: padding mask (batch of 3 sequences with lengths 6, 4, 8; D=8, h=2)")
rng = np.random.default_rng(0)
lengths = np.array([6, 4, 8]); Tm = lengths.max()
Xb = rng.standard_normal((3, Tm, 8))
for b, L in enumerate(lengths):
    Xb[b, L:] = 0.0                              # padded frames
mask = lengths_to_key_mask(lengths, Tm)
mha8 = MultiHeadAttentionNP(8, 2, rng=rng)
Yb_np, Ab_np = mha8(Xb, key_mask=mask)
for b, L in enumerate(lengths):
    Y_single, _ = mha8(Xb[b:b + 1, :L])          # same utterance, no padding at all
    d = np.abs(Yb_np[b, :L] - Y_single[0]).max()
    w_pad = Ab_np[b, :, :, L:].max() if L < Tm else 0.0
    log(f"   seq {b} (len {L}): max|padded - unpadded| = {d:.2e},  max weight on padding = {w_pad:.1e}")
    assert d < 1e-10 and w_pad < 1e-12
ours8 = MultiHeadSelfAttention(8, 2).double().load_from_numpy(mha8)
Yb_t, Ab_t = ours8(torch.tensor(Xb), torch.tensor(mask))
ref8 = torch.nn.MultiheadAttention(8, 2, batch_first=True).double()
with torch.no_grad():
    ref8.in_proj_weight.copy_(torch.tensor(np.concatenate([mha8.W_q.T, mha8.W_k.T, mha8.W_v.T])))
    ref8.in_proj_bias.zero_(); ref8.out_proj.bias.zero_()
    ref8.out_proj.weight.copy_(torch.tensor(mha8.W_o.T))
Yr, Ar = ref8(*(torch.tensor(Xb),) * 3, key_padding_mask=torch.tensor(~mask),  # True = ignore
              average_attn_weights=False)
log(f"   masked batch, ours vs nn.MultiheadAttention: max|dY| = "
    f"{np.abs(Yb_t.detach().numpy() - Yr.detach().numpy()).max():.2e}, "
    f"max|dA| = {np.abs(Ab_t.detach().numpy() - Ar.detach().numpy()).max():.2e}")
log(f"   NumPy vs PyTorch (ours), masked batch: max|dY| = "
    f"{np.abs(Yb_t.detach().numpy() - Yb_np).max():.2e}")

# ------------------------------------------------- 6. gradient check
log("\nVERIFICATION 4: autograd gradients of our attention vs finite differences")
q = torch.randn(2, 5, 3, requires_grad=True)
k = torch.randn(2, 5, 3, requires_grad=True)
v = torch.randn(2, 5, 3, requires_grad=True)
ok = torch.autograd.gradcheck(lambda a, b, c: scaled_dot_product_attention_torch(a, b, c)[0],
                              (q, k, v), eps=1e-6, atol=1e-7)
log(f"   torch.autograd.gradcheck passed: {ok}")
log("\nAll checks passed.")

# ------------------------------------------------- 7. figure of the toy weights
from plotstyle import ATTN_CMAP, TEXT, plt  # noqa: E402

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw=dict(width_ratios=[1, 1.15]))
ax = axes[0]
ax.imshow(X.T, aspect="auto", cmap="gray_r", origin="lower", vmin=-1.6, vmax=1.6)
for t in range(T):
    for f in range(D):
        ax.text(t, f, f"{X[t, f]:.1f}", ha="center", va="center", fontsize=7.5,
                color="white" if X[t, f] > 0.4 else TEXT)
ax.set_xticks(range(T), FRAMES, rotation=35); ax.set_yticks(range(D), ["low", "low-mid", "high-mid", "high"])
ax.set_title("Toy input X (standardised band energy)", loc="left")
for s in ax.spines.values():
    s.set_color("#b0b0b0"); s.set_visible(True)
ax = axes[1]
im = ax.imshow(A, cmap=ATTN_CMAP, vmin=0, vmax=1)
for a in range(T):
    for b in range(T):
        ax.text(b, a, f"{A[a, b]:.2f}", ha="center", va="center", fontsize=7.5,
                color="white" if A[a, b] > 0.55 else TEXT)
ax.set_xticks(range(T), FRAMES, rotation=35); ax.set_yticks(range(T), FRAMES)
ax.set_xlabel("key frame (attended to)"); ax.set_ylabel("query frame")
ax.set_title("Attention weights A = softmax(QK$^T$/$\\sqrt{d_k}$)", loc="left")
for s in ax.spines.values():
    s.set_visible(False)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="weight")
fig.tight_layout()
fig.savefig(OUT / "fig_worked_example.png")
log(f"\nSaved {OUT / 'fig_worked_example.png'} and {OUT / 'worked_example.txt'}")
