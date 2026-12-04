"""Manual NumPy components for EEEM030 Coursework 2, Part 3.

This first version implements the cross-entropy objective and the gradient
with respect to the FFN output logits. It is designed to work with the
NumpyFFN implementation supplied in ffn.py.

Expected shapes for the coursework network:
    logits: (B, 11)   - output logits for a batch of B recordings
    labels: (B,)      - integer class indices in the range 0..10
    loss:   scalar    - mean cross-entropy over the batch
    dZ3:    (B, 11)   - gradient of the mean loss with respect to logits

The hidden-layer and parameter gradients will be added in the next stage.
"""

from __future__ import annotations

import numpy as np

from ffn import log_softmax, softmax


N_CLASSES = 11


def cross_entropy_loss_and_grad(
    logits: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Return mean cross-entropy loss and its gradient with respect to logits.

    The derivative combines softmax and cross-entropy:

        dZ3 = (P - Y) / B

    where P is the softmax probability matrix, Y is the one-hot target
    matrix, and B is the batch size.

    Args:
        logits: Float array with shape (B, 11), before softmax.
        labels: Integer array with shape (B,), containing class indices
            from 0 through 10.

    Returns:
        A pair ``(loss, dZ3)`` where ``loss`` is the mean cross-entropy
        and ``dZ3`` has the same shape as ``logits``.

    Raises:
        ValueError: If the input dimensions, batch sizes, or labels are invalid.
    """
    logits = np.asarray(logits)
    labels = np.asarray(labels)

    if logits.ndim != 2 or logits.shape[1] != N_CLASSES:
        raise ValueError(
            f"logits must have shape (B, {N_CLASSES}); got {logits.shape}"
        )

    batch_size = logits.shape[0]
    if batch_size == 0:
        raise ValueError("logits must contain at least one example")

    if labels.shape != (batch_size,):
        raise ValueError(
            f"labels must have shape ({batch_size},); got {labels.shape}"
        )

    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must contain integer class indices")

    if np.any(labels < 0) or np.any(labels >= N_CLASSES):
        raise ValueError(f"labels must be in the range 0..{N_CLASSES - 1}")

    # Stable log-softmax avoids taking log of very small softmax values.
    log_probs = log_softmax(logits, axis=1)

    # Pick the log probability corresponding to the correct class per row.
    correct_log_probs = log_probs[np.arange(batch_size), labels]

    # Mean negative log-likelihood across the batch.
    loss = float(-np.mean(correct_log_probs))

    # Softmax probabilities and one-hot targets.
    probs = softmax(logits, axis=1)
    targets = np.zeros_like(probs)
    targets[np.arange(batch_size), labels] = 1.0

    # d(CE + softmax)/d(logits) = (probabilities - targets) / batch_size.
    dZ3 = (probs - targets) / batch_size

    return loss, dZ3


def backward(params, cache, dZ3):
    """Calculate gradients for all FFN weights and biases.

    dZ3 must be the gradient of the mean loss with respect to output logits,
    as returned by cross_entropy_loss_and_grad().
    """
    # Output layer: 128 -> 11
    dW3 = dZ3.T @ cache['H2']
    db3 = dZ3.sum(axis=0)

    # Hidden layer 2: pass gradient through W3 and ReLU
    dZ2 = (dZ3 @ params['W3']) * (cache['Z2'] > 0)
    dW2 = dZ2.T @ cache['H1']
    db2 = dZ2.sum(axis=0)

    # Hidden layer 1: pass gradient through W2 and ReLU
    dZ1 = (dZ2 @ params['W2']) * (cache['Z1'] > 0)
    dW1 = dZ1.T @ cache['H0']
    db1 = dZ1.sum(axis=0)

    return {
        'W1': dW1, 'b1': db1,
        'W2': dW2, 'b2': db2,
        'W3': dW3, 'b3': db3,
    }
