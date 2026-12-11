"""A tiny MLP with hand-written forward and backward passes.

One hidden stack of two ReLU layers with a linear readout, just enough
capacity to fit a sinusoid and small enough that meta-training runs on a
CPU in minutes.
"""

import numpy as np


def init_mlp(hidden=40, rng=None):
    """Return a dict of parameter arrays for a two-tanh-layer MLP.

    Xavier init: the net is smooth (tanh), which matters because the
    meta-gradient is built from finite-difference Hessian-vector products.
    """
    rng = np.random.default_rng(rng)
    return {
        "W1": rng.normal(0.0, np.sqrt(1.0 / 1.0), size=(1, hidden)),
        "b1": np.zeros(hidden),
        "W2": rng.normal(0.0, np.sqrt(1.0 / hidden), size=(hidden, hidden)),
        "b2": np.zeros(hidden),
        "W3": rng.normal(0.0, np.sqrt(1.0 / hidden), size=(hidden, 1)),
        "b3": np.zeros(1),
    }


def forward(params, X):
    """Return predictions and the cache the backward pass needs."""
    a1 = X @ params["W1"] + params["b1"]
    h1 = np.tanh(a1)
    a2 = h1 @ params["W2"] + params["b2"]
    h2 = np.tanh(a2)
    out = h2 @ params["W3"] + params["b3"]
    return out, (X, a1, h1, a2, h2)


def mse_loss_and_grad(params, X, y):
    """Mean squared error and its gradient with respect to every parameter."""
    pred, (X0, a1, h1, a2, h2) = forward(params, X)
    diff = pred - y
    n = X.shape[0] * diff.shape[1]
    loss = float(np.sum(diff * diff)) / n

    d = 2.0 * diff / n
    grads = {"W3": h2.T @ d, "b3": d.sum(axis=0)}
    dh2 = d @ params["W3"].T
    da2 = dh2 * (1.0 - h2 * h2)
    grads["W2"] = h1.T @ da2
    grads["b2"] = da2.sum(axis=0)
    dh1 = da2 @ params["W2"].T
    da1 = dh1 * (1.0 - h1 * h1)
    grads["W1"] = X0.T @ da1
    grads["b1"] = da1.sum(axis=0)
    return loss, grads


def param_add(params, other, scale=1.0):
    return {k: params[k] + scale * other[k] for k in params}


def param_sub(params, other, scale=1.0):
    return {k: params[k] - scale * other[k] for k in params}


def param_scale(params, s):
    return {k: s * v for k, v in params.items()}


def param_norm(params):
    return float(np.sqrt(sum(np.sum(v * v) for v in params.values())))
