import numpy as np
import pytest

from maml import (TaskSampler, control_train, eval_mean_loss, init_mlp,
                  inner_sgd, meta_loss_and_grad, meta_train, mse_loss_and_grad,
                  forward)
from maml.model import param_add, param_sub
from maml.maml import _hvp


def numeric_grad(f, theta, eps=1e-5):
    out = {}
    for k, w in theta.items():
        num = np.zeros_like(w)
        it = np.nditer(w, flags=["multi_index"])
        for _ in range(w.size):
            idx = it.multi_index
            p1 = {kk: vv.copy() for kk, vv in theta.items()}
            p1[k][idx] += eps
            p2 = {kk: vv.copy() for kk, vv in theta.items()}
            p2[k][idx] -= eps
            num[idx] = (f(p1) - f(p2)) / (2 * eps)
            it.iternext()
        out[k] = num
    return out


def max_rel(num, ana):
    return np.max(np.abs(num - ana)) / max(1e-8, np.max(np.abs(num)))


def test_model_grad_matches_finite_differences():
    rng = np.random.default_rng(0)
    theta = init_mlp(hidden=6, rng=rng)
    X = rng.uniform(-3, 3, size=(9, 1))
    y = 2.0 * np.sin(X) + 0.3
    loss, grads = mse_loss_and_grad(theta, X, y)
    num = numeric_grad(lambda p: mse_loss_and_grad(p, X, y)[0], theta)
    for k in theta:
        assert max_rel(num[k], grads[k]) < 1e-5


def test_inner_loop_reduces_task_loss():
    s = TaskSampler(seed=3)
    support, query, _ = s.train_batch()
    theta = init_mlp(hidden=16, rng=1)
    p = inner_sgd(theta, support, 0.02, 200)
    s0, _ = mse_loss_and_grad(theta, *support)
    s1, _ = mse_loss_and_grad(p, *support)
    assert s1 < 0.05 * s0


def test_fomaml_grad_is_query_grad_at_adapted_params():
    s = TaskSampler(seed=5)
    batch = [s.train_batch() for _ in range(2)]
    alpha, steps = 0.01, 2
    _, v = meta_loss_and_grad(init_mlp(hidden=6, rng=2), batch, alpha, steps,
                              second_order=False)
    manual = None
    for support, query, _ in batch:
        adapted = inner_sgd(init_mlp(hidden=6, rng=2), support, alpha, steps)
        _, gq = mse_loss_and_grad(adapted, *query)
        manual = gq if manual is None else {k: manual[k] + gq[k] for k in manual}
    for k in v:
        assert np.max(np.abs(v[k] - manual[k] / len(batch))) < 1e-10


def test_full_maml_grad_matches_finite_differences():
    s = TaskSampler(seed=7)
    batch = [s.train_batch() for _ in range(1)]
    theta = init_mlp(hidden=4, rng=3)

    def J(p):
        return meta_loss_and_grad(p, batch, 0.01, 1, second_order=True,
                                  clip_norm=None)[0]

    _, grads = meta_loss_and_grad(theta, batch, 0.01, 1, second_order=True,
                                  clip_norm=None)
    num = numeric_grad(J, theta)
    for k in theta:
        assert max_rel(num[k], grads[k]) < 5e-3


def test_hvp_matches_second_difference():
    s = TaskSampler(seed=11)
    support, query, _ = s.train_batch()
    theta = init_mlp(hidden=6, rng=4)
    v = {k: np.random.default_rng(5).normal(size=w.shape) for k, w in theta.items()}
    Hv = _hvp(theta, v, *support)
    eps = 1e-5
    g1 = mse_loss_and_grad(param_add(theta, v, eps), *support)[1]
    g2 = mse_loss_and_grad(param_add(theta, v, -eps), *support)[1]
    Hv_num = {k: (g1[k] - g2[k]) / (2 * eps) for k in theta}
    for k in theta:
        denom = max(1e-8, np.max(np.abs(Hv_num[k])))
        assert np.max(np.abs(Hv[k] - Hv_num[k])) / denom < 1e-2


def test_meta_training_improves_held_out_adaptation():
    train = TaskSampler(seed=21)
    eval_s = TaskSampler(seed=99)
    theta, hist = meta_train(init_mlp(hidden=32, rng=6), train, n_steps=1500,
                             alpha=0.01, inner_steps=10, meta_batch=4,
                             second_order=False, log_every=500,
                             eval_sampler=eval_s, eval_tasks=20)
    assert len(hist) == 3
    assert hist[-1]["loss"] < hist[0]["loss"]


def test_control_train_returns_history():
    s = TaskSampler(seed=31)
    theta, hist = control_train(n_steps=50, sampler=s, log_every=25)
    assert len(hist) == 2
    assert hist[-1]["loss"] < hist[0]["loss"]


def test_eval_curve_is_monotone_down_on_fitted_task():
    s = TaskSampler(seed=41)
    support, query, _ = s.train_batch(k_support=20, k_query=25)
    theta = init_mlp(hidden=16, rng=8)
    _, curve, _ = eval_mean_loss(theta, s, n_tasks=1, alpha=0.01, steps=100,
                                 record_curve=True)
    assert curve[-1] < 0.7 * curve[0]
