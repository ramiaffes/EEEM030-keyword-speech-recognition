"""
attention.py
EEEM030 Coursework 2, Part 4: attention mechanism implemented from scratch.

Everything here is written with NumPy array operations or plain PyTorch tensor
operations (matmul, exp, sum, nn.Linear). nn.MultiheadAttention and
F.scaled_dot_product_attention are NOT used here; they appear only in
worked_example.py as independent references to check our numbers.

Shape conventions used throughout
    B    batch size
    T    number of frames (T_q for queries, T_k for keys/values)
    D    model width d_model (= n_heads * d_k)
    h    number of heads
    d_k  width of one head

    X         (B, T, D)          input sequence (e.g. projected log-mel frames)
    Q, K, V   (B, h, T, d_k)     per-head projections
    scores    (B, h, T_q, T_k)   Q K^T / sqrt(d_k)
    weights   (B, h, T_q, T_k)   softmax over the last axis (each row sums to 1)
    key_mask  (B, T_k)  bool     True = real frame, False = padding

Note on the formula in the brief: the handout prints softmax(QK^T / sqrt(d_k))
without the trailing V. The full definition (Vaswani et al., 2017, eq. 1) is
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
and that is what is implemented below.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

NEG_INF_NP = -1e9  # large negative number used to mask scores in NumPy


# =============================================================================
# NumPy implementation
# =============================================================================
def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax: subtract the row max before exp().

    softmax(x)_i = exp(x_i - m) / sum_j exp(x_j - m),  m = max_j x_j
    Subtracting m does not change the result but prevents overflow in exp().
    """
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def expand_key_mask(key_mask: np.ndarray | torch.Tensor):
    """(B, T_k) -> (B, 1, 1, T_k) so it broadcasts over heads and query rows."""
    return key_mask[:, None, None, :]


def lengths_to_key_mask(lengths, T: int) -> np.ndarray:
    """Utterance lengths -> boolean mask (B, T), True for real frames."""
    lengths = np.asarray(lengths)
    return np.arange(T)[None, :] < lengths[:, None]


def scaled_dot_product_attention(Q, K, V, mask=None, scale: bool = True):
    """Scaled dot-product attention, NumPy.

    Q: (..., T_q, d_k)   K: (..., T_k, d_k)   V: (..., T_k, d_v)
    mask: boolean array broadcastable to (..., T_q, T_k); False entries are
          excluded (their weight becomes exactly 0 after the softmax).
    scale: divide by sqrt(d_k) (set False only for the sqrt(d_k) experiment).

    Returns
        out     (..., T_q, d_v)   weighted sum of value vectors
        weights (..., T_q, T_k)   attention weights, rows sum to 1
    """
    d_k = Q.shape[-1]
    scores = Q @ np.swapaxes(K, -1, -2)                 # (..., T_q, T_k)
    if scale:
        scores = scores / np.sqrt(d_k)
    if mask is not None:
        scores = np.where(mask, scores, NEG_INF_NP)     # padded keys -> -1e9
    weights = softmax(scores, axis=-1)                  # (..., T_q, T_k)
    out = weights @ V                                   # (..., T_q, d_v)
    return out, weights


class MultiHeadAttentionNP:
    """Multi-head attention, forward pass only, NumPy.

    MultiHead(X) = Concat(head_1, ..., head_h) W_o + b_o
    head_i       = Attention(X W_q^(i), X W_k^(i), X W_v^(i))

    The h per-head projections are stored as one (D, D) matrix each for Q, K
    and V; columns [i*d_k:(i+1)*d_k] belong to head i. This is the standard
    trick: one big matmul, then reshape into heads.

    Parameter count: 4 * (D*D + D)  (W_q, W_k, W_v, W_o with biases).
    """

    def __init__(self, d_model: int, n_heads: int, rng: np.random.Generator | None = None):
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model, self.n_heads = d_model, n_heads
        self.d_k = d_model // n_heads
        rng = np.random.default_rng(0) if rng is None else rng
        lim = np.sqrt(6.0 / (2 * d_model))  # Glorot/Xavier uniform
        init = lambda: rng.uniform(-lim, lim, size=(d_model, d_model))
        self.W_q, self.W_k, self.W_v, self.W_o = init(), init(), init(), init()
        self.b_q = np.zeros(d_model)
        self.b_k = np.zeros(d_model)
        self.b_v = np.zeros(d_model)
        self.b_o = np.zeros(d_model)

    def n_params(self) -> int:
        return 4 * (self.d_model * self.d_model + self.d_model)

    def split_heads(self, X: np.ndarray) -> np.ndarray:
        """(B, T, D) -> (B, h, T, d_k)"""
        B, T, _ = X.shape
        return X.reshape(B, T, self.n_heads, self.d_k).transpose(0, 2, 1, 3)

    def merge_heads(self, X: np.ndarray) -> np.ndarray:
        """(B, h, T, d_k) -> (B, T, D)"""
        B, h, T, d_k = X.shape
        return X.transpose(0, 2, 1, 3).reshape(B, T, h * d_k)

    def forward(self, X: np.ndarray, key_mask: np.ndarray | None = None,
                X_kv: np.ndarray | None = None, return_details: bool = False):
        """X: (B, T_q, D). X_kv: optional (B, T_k, D) for cross-attention
        (defaults to X, i.e. self-attention). key_mask: (B, T_k) bool."""
        X_kv = X if X_kv is None else X_kv
        Q = self.split_heads(X @ self.W_q + self.b_q)       # (B, h, T_q, d_k)
        K = self.split_heads(X_kv @ self.W_k + self.b_k)    # (B, h, T_k, d_k)
        V = self.split_heads(X_kv @ self.W_v + self.b_v)    # (B, h, T_k, d_k)
        mask = None if key_mask is None else expand_key_mask(key_mask)
        ctx, weights = scaled_dot_product_attention(Q, K, V, mask)  # (B,h,T_q,d_k)
        out = self.merge_heads(ctx) @ self.W_o + self.b_o   # (B, T_q, D)
        if return_details:
            return out, weights, dict(Q=Q, K=K, V=V, ctx=ctx)
        return out, weights

    __call__ = forward


# =============================================================================
# PyTorch implementation (tensor ops only, autograd gives the backward pass)
# =============================================================================
def softmax_torch(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Same stable softmax as the NumPy version, written with tensor ops."""
    x = x - x.amax(dim=dim, keepdim=True)
    e = torch.exp(x)
    return e / e.sum(dim=dim, keepdim=True)


def scaled_dot_product_attention_torch(Q, K, V, mask=None, scale: bool = True):
    """Scaled dot-product attention with plain tensor ops (no F.scaled_dot_product_attention).

    Shapes as in the NumPy version. mask: bool tensor, True = keep.
    Masked scores are set to the most negative finite value of the dtype
    (not -inf), so a row that is fully masked gives uniform weights rather than NaN.
    """
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1)                    # (..., T_q, T_k)
    if scale:
        scores = scores / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    weights = softmax_torch(scores, dim=-1)
    return weights @ V, weights


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention as an nn.Module, built from our own SDPA.

    Uses nn.Linear for the four projections. nn.Linear computes x @ W.T + b,
    so to copy weights from MultiHeadAttentionNP (which computes x @ W + b)
    we transpose: linear.weight = W.T  (see load_from_numpy).
    """

    def __init__(self, d_model: int, n_heads: int, attn_dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model, self.n_heads = d_model, n_heads
        self.d_k = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(attn_dropout)
        for lin in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape                                   # (B, T, D)
        return x.view(B, T, self.n_heads, self.d_k).transpose(1, 2)  # (B, h, T, d_k)

    def merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, h, T, d_k = x.shape                              # (B, h, T, d_k)
        return x.transpose(1, 2).contiguous().view(B, T, h * d_k)    # (B, T, D)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor | None = None):
        """x: (B, T, D); key_mask: (B, T) bool, True = real frame.
        Returns out (B, T, D) and weights (B, h, T, T)."""
        Q = self.split_heads(self.q_proj(x))
        K = self.split_heads(self.k_proj(x))
        V = self.split_heads(self.v_proj(x))
        mask = None if key_mask is None else expand_key_mask(key_mask)
        d_k = Q.size(-1)
        scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = softmax_torch(scores, dim=-1)              # (B, h, T, T)
        ctx = self.attn_dropout(weights) @ V                 # (B, h, T, d_k)
        return self.o_proj(self.merge_heads(ctx)), weights

    @torch.no_grad()
    def load_from_numpy(self, mha: MultiHeadAttentionNP) -> "MultiHeadSelfAttention":
        pairs = [(self.q_proj, mha.W_q, mha.b_q), (self.k_proj, mha.W_k, mha.b_k),
                 (self.v_proj, mha.W_v, mha.b_v), (self.o_proj, mha.W_o, mha.b_o)]
        for lin, W, b in pairs:
            lin.weight.copy_(torch.as_tensor(W.T, dtype=lin.weight.dtype))
            lin.bias.copy_(torch.as_tensor(b, dtype=lin.bias.dtype))
        return self


class AttentionPooling(nn.Module):
    """Summarise a variable-length sequence with one learned query vector.

    pooled = sum_t w_t * v_t,   w = softmax(q . k_t / sqrt(d))  over real frames
    This is attention with T_q = 1 (cf. the [CLS] token idea). Its weight vector
    w (one value per frame) shows directly which frames the classifier uses,
    which is what the attention visualisations in Part 4 ask about.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(d_model) / math.sqrt(d_model))
        self.k_proj = nn.Linear(d_model, d_model)

    def forward(self, h: torch.Tensor, key_mask: torch.Tensor | None = None):
        B, T, D = h.shape
        Q = self.query.view(1, 1, 1, D).expand(B, 1, 1, D)        # (B, 1, 1, D)
        K = self.k_proj(h).unsqueeze(1)                           # (B, 1, T, D)
        V = h.unsqueeze(1)                                        # (B, 1, T, D)
        mask = None if key_mask is None else expand_key_mask(key_mask)
        pooled, w = scaled_dot_product_attention_torch(Q, K, V, mask)
        return pooled[:, 0, 0, :], w[:, 0, 0, :]                  # (B, D), (B, T)


def sinusoidal_positional_encoding(T: int, d_model: int) -> torch.Tensor:
    """PE[t, 2i] = sin(t / 10000^(2i/D)),  PE[t, 2i+1] = cos(t / 10000^(2i/D)).  -> (T, D)"""
    pos = torch.arange(T, dtype=torch.float32)[:, None]
    i = torch.arange(0, d_model, 2, dtype=torch.float32)[None, :]
    angle = pos / torch.pow(10000.0, i / d_model)
    pe = torch.zeros(T, d_model)
    pe[:, 0::2] = torch.sin(angle)
    pe[:, 1::2] = torch.cos(angle)
    return pe
