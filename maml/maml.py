"""MAML inner loop, the full second-order meta-gradient, and training loops.

The outer gradient of the meta-objective

    J(theta) = L(theta_k)  with  theta_i = theta_{i-1} - alpha g(theta_{i-1})

is v = dL/dtheta_k pushed back through the chain of Jacobians
(I - alpha H(theta_i)). Each Hessian-vector product is computed by a
central difference of the inner-loss gradient, which keeps every step
hand-written NumPy and still gives the true second-order gradient.
"""

import numpy as np

from .model import init_mlp, mse_loss_and_grad, param_add, param_sub, param_norm


def clip_grad(grads, cap):
    """Norm-clip a gradient dict; cap=None disables clipping."""
    """Norm-clip a gradient dict. Plain SGD on this little net diverges on a
    few percent of tasks at the paper's step size, so the inner loop clips."""
    if cap is None:
        return grads
    n = np.sqrt(sum(np.sum(v * v) for v in grads.values()))
    if n > cap:
        return {k: v * (cap / n) for k, v in grads.items()}
    return grads


def inner_sgd(params, support, alpha, steps, clip_norm=None):
    """Adapt theta by plain SGD on the support set; returns the adapted params."""
    xs, ys = support
    for _ in range(steps):
        _, grads = mse_loss_and_grad(params, xs, ys)
        params = param_sub(params, clip_grad(grads, clip_norm), alpha)
    return params


def _grad_at(params, xs, ys):
    return mse_loss_and_grad(params, xs, ys)[1]


def _hvp(params, v, xs, ys, eps=1e-4):
    """Hessian-vector product of the inner loss, by central differences."""
    nrm = param_norm(v)
    if nrm < 1e-12:
        return {k: np.zeros_like(w) for k, w in v.items()}
    d = {k: w / nrm for k, w in v.items()}
    g1 = _grad_at(param_add(params, d, eps), xs, ys)
    g2 = _grad_at(param_sub(params, d, eps), xs, ys)
    Hv = {k: (g1[k] - g2[k]) / (2.0 * eps) * nrm for k in v}
    return Hv


def meta_loss_and_grad(theta, tasks, alpha, steps, second_order=True,
                       clip_norm=None):
    """J(theta) and its gradient for one batch of tasks.

    tasks: list of (support, query) pairs. Returns the mean query loss
    after adaptation and dJ/dtheta.
    """
    total_v = None
    total_loss = 0.0
    for support, query in ((t[0], t[1]) for t in tasks):
        params = theta
        trace = []
        for _ in range(steps):
            _, g = mse_loss_and_grad(params, *support)
            g = clip_grad(g, clip_norm)
            trace.append(params)
            params = param_sub(params, g, alpha)

        loss, v = mse_loss_and_grad(params, *query)
        if second_order:
            for p in reversed(trace):
                xs, ys = support
                Hv = _hvp(p, v, xs, ys)
                v = {k: v[k] - alpha * Hv[k] for k in v}
        total_loss += loss
        total_v = v if total_v is None else {k: total_v[k] + v[k] for k in v}

    m = len(tasks)
    return total_loss / m, {k: val / m for k, val in total_v.items()}


def adam_update(theta, grad, m, v, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    m = {k: b1 * m[k] + (1 - b1) * grad[k] for k in theta}
    v = {k: b2 * v[k] + (1 - b2) * grad[k] ** 2 for k in theta}
    t += 1
    mhat = {k: m[k] / (1 - b1 ** t) for k in theta}
    vhat = {k: v[k] / (1 - b2 ** t) for k in theta}
    theta = {k: theta[k] - lr * mhat[k] / (np.sqrt(vhat[k]) + eps) for k in theta}
    return theta, m, v, t


def meta_train(init, sampler, n_steps, alpha=0.01, inner_steps=10,
               meta_batch=4, meta_lr=1e-3, second_order=True, log_every=500,
               eval_sampler=None, eval_tasks=20, clip_norm=None):
    """Train an init by MAML. Returns (theta, history).

    history logs step and the mean post-adaptation query loss on the
    evaluation tasks when eval_sampler is given, else on the training batch.
    """
    theta = {k: w.copy() for k, w in init.items()}
    m = {k: np.zeros_like(w) for k, w in theta.items()}
    v = {k: np.zeros_like(w) for k, w in theta.items()}
    t = 0
    history = []
    for step in range(1, n_steps + 1):
        tasks = [sampler.train_batch() for _ in range(meta_batch)]
        loss, grad = meta_loss_and_grad(theta, tasks, alpha, inner_steps,
                                        second_order=second_order,
                                        clip_norm=clip_norm)
        theta, m, v, t = adam_update(theta, grad, m, v, t, lr=meta_lr)
        if log_every and step % log_every == 0:
            if eval_sampler is not None:
                loss = eval_mean_loss(theta, eval_sampler, n_tasks=eval_tasks,
                                      alpha=alpha, steps=inner_steps)
            history.append({"step": step, "loss": loss})
    return theta, history


def eval_mean_loss(theta, sampler, n_tasks=100, alpha=0.01, steps=10,
                   record_curve=False, clip_norm=None):
    """Mean post-adaptation query loss over held-out tasks.

    With record_curve, returns the per-inner-step mean loss list as well.
    """
    curves = [] if record_curve else None
    total = 0.0
    for _ in range(n_tasks):
        support, query = sampler.eval_task()[:2]
        p = theta
        curve = []
        for s in range(steps + 1):
            loss, _ = mse_loss_and_grad(p, *query)
            curve.append(loss)
            if s < steps:
                p = inner_sgd(p, support, alpha, 1, clip_norm=clip_norm)
        total += curve[-1]
        if record_curve:
            curves.append(curve)
    mean = total / n_tasks
    if record_curve:
        curves = np.array(curves)
        return mean, curves.mean(axis=0), curves[:, -1]
    return mean


def control_train(n_steps, sampler, meta_batch=4, meta_lr=1e-3,
                  points_per_task=32, log_every=500):
    """The usual baseline: fit the average of sampled tasks directly.

    Same optimizer and data stream as meta_train, but no inner loop, so the
    init only ever sees the average task rather than learning to adapt.
    """
    theta = init_mlp(rng=123)
    m = {k: np.zeros_like(w) for k, w in theta.items()}
    v = {k: np.zeros_like(w) for k, w in theta.items()}
    t = 0
    history = []
    for step in range(1, n_steps + 1):
        grad = None
        loss = 0.0
        for _ in range(meta_batch):
            support, query, _ = sampler.train_batch()
            all_x = np.vstack([support[0], query[0]])
            all_y = np.vstack([support[1], query[1]])
            l, g = mse_loss_and_grad(theta, all_x, all_y)
            loss += l
            grad = g if grad is None else {k: grad[k] + g[k] for k in grad}
        grad = {k: val / meta_batch for k, val in grad.items()}
        theta, m, v, t = adam_update(theta, grad, m, v, t, lr=meta_lr)
        if log_every and step % log_every == 0:
            history.append({"step": step, "loss": loss / meta_batch})
    return theta, history
