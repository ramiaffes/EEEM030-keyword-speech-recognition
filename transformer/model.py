"""
Speech Transformer encoder for 11-class isolated-word classification from 80-band
log-mel spectrograms.

Architecture: Conv1d temporal subsampling, sinusoidal positional encoding,
post-LN Transformer encoder blocks, and masked mean pooling over valid frames.
By default, attention blocks use CustomMHA (wrapping MultiHeadSelfAttention from
section4_attention/attention.py); TorchMHA is retained for numerical verification.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import torch
from torch import nn

_HERE = Path(__file__).resolve().parent
for _cand in (
    os.environ.get('EEEM030_ATTN'),
    str(_HERE.parent / 'section4_attention'),
    str(_HERE),
):
    if _cand and (Path(_cand) / 'attention.py').exists():
        if _cand not in sys.path:
            sys.path.insert(0, _cand)
        break

from attention import MultiHeadSelfAttention as _Part4MHSA  # noqa: E402


class CustomMHA(nn.Module):
    """Adapter around section4_attention.attention.MultiHeadSelfAttention.

    Maps key_padding_mask (True indicates padded positions) to key_mask
    (True indicates valid positions) expected by the underlying implementation.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.mha = _Part4MHSA(d_model, n_heads, attn_dropout=dropout)

    def forward(self, x, key_padding_mask=None):
        key_mask = None if key_padding_mask is None else ~key_padding_mask
        return self.mha(x, key_mask=key_mask)


class TorchMHA(nn.Module):
    """Reference wrapper around nn.MultiheadAttention for equivalence verification."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

    def forward(self, x, key_padding_mask=None):
        out, weights = self.mha(x, x, x, key_padding_mask=key_padding_mask,
                                need_weights=True, average_attn_weights=False)
        return out, weights


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding supporting variable sequence lengths."""

    def __init__(self, d_model: int, max_len: int = 1000):
        super().__init__()
        t = torch.arange(max_len).unsqueeze(1)
        inv_freq = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(t * inv_freq)
        pe[:, 1::2] = torch.cos(t * inv_freq)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[: x.shape[1]]


class ConvSubsampling(nn.Module):
    """Temporal downsampling via stride-2 Conv1d layers, or linear projection if n_layers == 0."""

    def __init__(self, n_mels: int, d_model: int, n_layers: int = 2):
        super().__init__()
        self.n_layers = n_layers
        if n_layers == 0:
            self.proj = nn.Linear(n_mels, d_model)
        else:
            layers, c_in = [], n_mels
            for _ in range(n_layers):
                layers += [nn.Conv1d(c_in, d_model, kernel_size=3, stride=2, padding=1), nn.ReLU()]
                c_in = d_model
            self.conv = nn.Sequential(*layers)

    def out_lengths(self, lengths):
        for _ in range(self.n_layers):
            lengths = torch.div(lengths - 1, 2, rounding_mode='floor') + 1
        return lengths

    def forward(self, x, lengths):
        if self.n_layers == 0:
            return self.proj(x), lengths
        y = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return y, self.out_lengths(lengths)


class EncoderBlock(nn.Module):
    """Post-LN Transformer encoder block (multi-head self-attention and FFN with residual connections)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float, attn_cls=CustomMHA):
        super().__init__()
        self.attn = attn_cls(d_model, n_heads, dropout)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(d_ff, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask):
        a, weights = self.attn(x, key_padding_mask=pad_mask)
        x = self.norm1(x + self.drop(a))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x, weights


class SpeechTransformer(nn.Module):
    """Transformer encoder classifier for variable-length log-mel sequences."""

    def __init__(self, n_mels=80, n_classes=11, d_model=64, n_heads=4, d_ff=128, n_layers=2,
                 dropout=0.1, subsample_layers=2, attn_cls=CustomMHA):
        super().__init__()
        self.front = ConvSubsampling(n_mels, d_model, subsample_layers)
        self.pos = SinusoidalPositionalEncoding(d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(EncoderBlock(d_model, n_heads, d_ff, dropout, attn_cls)
                                    for _ in range(n_layers))
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x, lengths, return_attention=False):
        h, lengths = self.front(x, lengths)
        t = torch.arange(h.shape[1], device=h.device)
        pad_mask = t[None, :] >= lengths[:, None]

        h = self.drop(self.pos(h))
        attn = []
        for block in self.blocks:
            h, w = block(h, pad_mask)
            attn.append(w)

        keep = (~pad_mask).unsqueeze(-1).float()
        pooled = (h * keep).sum(1) / keep.sum(1).clamp(min=1.0)
        logits = self.head(pooled)
        return (logits, attn, lengths) if return_attention else logits

    def n_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

