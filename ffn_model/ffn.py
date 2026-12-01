"""EEEM030 CW2 Group 3 · Feed-forward network (FFN), forward pass.

Two implementations of the same multi-layer perceptron:
    * NumpyFFN  - from scratch with NumPy (brief Section 2, step 2)
    * TorchFFN  - the same architecture as a PyTorch nn.Module (step 3)
plus helpers to copy weights between them for the numerical check (step 4).

Architecture (default dims = (160, 256, 128, 11)):

    x (160)  ->  Linear 160->256  ->  ReLU  ->  Linear 256->128  ->  ReLU  ->  Linear 128->11  ->  softmax
    input        W1 (256,160) b1 (256)          W2 (128,256) b2 (128)          W3 (11,128) b3 (11)

    Parameters: 160*256 + 256  =  41,216
                256*128 + 128  =  32,896
                128*11  + 11   =   1,419
                total          =  75,531

Notation follows the lectures (column vectors, one recording):
    h0 = x,   z_l = W_l h_{l-1} + b_l,   h_l = ReLU(z_l)  for l = 1, 2,
    z_3 = W_3 h_2 + b_3   (logits),      p = softmax(z_3).
For a batch stored as rows, X has shape (B, 160) and Z_l = H_{l-1} W_l^T + b_l.
Weights use PyTorch's nn.Linear layout, W_l of shape (out_features, in_features),
so the two implementations hold identical arrays.

Input: the 160-D pooled vectors from the data-preparation chapter
(80 per-band time means followed by 80 per-band time maxima), file prepared/*.npz, key 'pooled'.
Output: 11 classes, one per word in Table 1 of the brief (the brief's "10 classes" line
is a leftover from the digit tutorial; the data has 11 words).
"""
from __future__ import annotations

import numpy as np

DIMS = (160, 256, 128, 11)          # input, hidden 1, hidden 2, output


# ---------------------------------------------------------------- NumPy version
def relu(z):
    return np.maximum(z, 0.0)


def softmax(z, axis=-1):
    """Numerically stable softmax: subtracting the row maximum leaves the result
    unchanged (it cancels in the ratio) but stops exp() overflowing for large logits."""
    shifted = z - z.max(axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=axis, keepdims=True)


def log_softmax(z, axis=-1):
    """log p_k = z_k - logsumexp(z); stable for any logit size (used with NLL loss)."""
    shifted = z - z.max(axis=axis, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=axis, keepdims=True))


def he_init(dims=DIMS, seed=30, output_gain=1.0, dtype=np.float32):
    """He (Kaiming) normal initialisation, suited to ReLU layers:
    W_l ~ N(0, 2 / fan_in), b_l = 0. Keeps the activation variance roughly
    constant from layer to layer so the untrained network neither saturates nor dies.

    output_gain scales the last layer's weights only. With 1.0 the untrained logits have
    a standard deviation near 1, so the softmax already makes confident (random) guesses;
    a small gain such as 0.1 gives near-uniform initial probabilities (loss close to ln 11)."""
    rng = np.random.default_rng(seed)
    params = {}
    n_layers = len(dims) - 1
    for l, (n_in, n_out) in enumerate(zip(dims[:-1], dims[1:]), start=1):
        gain = output_gain if l == n_layers else 1.0
        params[f'W{l}'] = (gain * rng.standard_normal((n_out, n_in)) * np.sqrt(2.0 / n_in)).astype(dtype)
        params[f'b{l}'] = np.zeros(n_out, dtype=dtype)
    return params


class NumpyFFN:
    """MLP with ReLU hidden layers and a softmax output, written with NumPy only.

    forward() returns the softmax probabilities and a cache of every intermediate
    quantity (Z_l, H_l) so the backpropagation chapter can reuse it directly.
    """

    def __init__(self, params: dict[str, np.ndarray]):
        self.params = params
        self.n_layers = len(params) // 2
        for l in range(1, self.n_layers + 1):                       # shape checks
            W, b = params[f'W{l}'], params[f'b{l}']
            assert W.ndim == 2 and b.shape == (W.shape[0],), f'layer {l}: bad shapes'
            if l > 1:
                assert W.shape[1] == params[f'W{l - 1}'].shape[0], f'layer {l} input size mismatch'

    @property
    def dims(self):
        return (self.params['W1'].shape[1],) + tuple(self.params[f'W{l}'].shape[0]
                                                     for l in range(1, self.n_layers + 1))

    def n_parameters(self):
        return int(sum(p.size for p in self.params.values()))

    def logits(self, X):
        return self.forward(X)[1][f'Z{self.n_layers}']

    def forward(self, X):
        """X: (B, 160) batch of pooled vectors, one recording per row.

        Shapes for the default dims, B = batch size:
            H0 = X                 (B, 160)
            Z1 = H0 W1^T + b1      (B, 160) x (160, 256) + (256,)  -> (B, 256)
            H1 = ReLU(Z1)          (B, 256)
            Z2 = H1 W2^T + b2      (B, 256) x (256, 128) + (128,)  -> (B, 128)
            H2 = ReLU(Z2)          (B, 128)
            Z3 = H2 W3^T + b3      (B, 128) x (128, 11)  + (11,)   -> (B, 11)   logits
            P  = softmax(Z3)       (B, 11), each row sums to 1
        """
        X = np.atleast_2d(X)
        assert X.shape[1] == self.dims[0], f'expected {self.dims[0]} inputs, got {X.shape[1]}'
        cache = {'H0': X}
        H = X
        for l in range(1, self.n_layers + 1):
            Z = H @ self.params[f'W{l}'].T + self.params[f'b{l}']    # affine layer
            cache[f'Z{l}'] = Z
            if l < self.n_layers:                                     # hidden layers only
                H = relu(Z)
                cache[f'H{l}'] = H
        P = softmax(Z)
        cache['P'] = P
        return P, cache

    def forward_column(self, x):
        """Single recording in the lectures' column-vector form, x of shape (160, 1):
        z_l = W_l h_{l-1} + b_l. Gives the same numbers as one row of forward()."""
        h = np.asarray(x).reshape(-1, 1)
        for l in range(1, self.n_layers + 1):
            z = self.params[f'W{l}'] @ h + self.params[f'b{l}'].reshape(-1, 1)
            h = relu(z) if l < self.n_layers else z
        return softmax(z, axis=0), z

    def predict(self, X):
        return self.forward(X)[0].argmax(axis=1)


# -------------------------------------------------------------- PyTorch version
try:
    import torch
    from torch import nn
except ImportError:                    # NumPy part still usable without torch
    torch = None
    nn = None

if nn is not None:
    class TorchFFN(nn.Module):
        """The same MLP with nn.Linear layers. forward() returns logits (B, 11);
        apply torch.softmax for probabilities, or use them directly with
        nn.CrossEntropyLoss / log_softmax + NLL loss when training (Section 3)."""

        def __init__(self, dims=DIMS, dropout=0.0, dtype=torch.float32):
            super().__init__()
            self.linear1 = nn.Linear(dims[0], dims[1], dtype=dtype)   # W1 (256,160), b1 (256)
            self.linear2 = nn.Linear(dims[1], dims[2], dtype=dtype)   # W2 (128,256), b2 (128)
            self.linear3 = nn.Linear(dims[2], dims[3], dtype=dtype)   # W3 (11,128),  b3 (11)
            self.relu = nn.ReLU()
            self.dropout = nn.Dropout(dropout)                        # p = 0: identity (Section 3 may use it)

        def forward(self, x):                                          # x: (B, 160)
            h1 = self.dropout(self.relu(self.linear1(x)))              # (B, 256)
            h2 = self.dropout(self.relu(self.linear2(h1)))             # (B, 128)
            return self.linear3(h2)                                    # (B, 11) logits

        def n_parameters(self):
            return sum(p.numel() for p in self.parameters())

    def numpy_to_torch(params, model):
        """Copy NumPy parameters into a TorchFFN (exact copies, same layout)."""
        with torch.no_grad():
            for l in (1, 2, 3):
                layer = getattr(model, f'linear{l}')
                layer.weight.copy_(torch.from_numpy(params[f'W{l}']))
                layer.bias.copy_(torch.from_numpy(params[f'b{l}']))
        return model

    def torch_to_numpy(model):
        """Read a TorchFFN's parameters into the NumpyFFN dictionary format."""
        return {f'{k}{l}': getattr(getattr(model, f'linear{l}'), name).detach().cpu().numpy().copy()
                for l in (1, 2, 3) for k, name in (('W', 'weight'), ('b', 'bias'))}
