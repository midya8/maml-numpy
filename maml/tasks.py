"""Sinusoid regression tasks, the standard few-shot testbed."""

import numpy as np


def sample_task(rng):
    """A random y = a sin(x + b) function."""
    amp = rng.uniform(0.1, 5.0)
    phase = rng.uniform(0.0, np.pi)

    def f(x):
        return amp * np.sin(x + phase)

    return f, (amp, phase)


def sample_points(rng, f, n):
    x = rng.uniform(-5.0, 5.0, size=(n, 1))
    return x, f(x)


class TaskSampler:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def train_batch(self, k_support=5, k_query=15):
        """One meta-training task: support set plus a query set."""
        f, _ = sample_task(self.rng)
        xs, ys = sample_points(self.rng, f, k_support)
        xq, yq = sample_points(self.rng, f, k_query)
        return (xs, ys), (xq, yq), f

    def eval_task(self, k_support=5, k_query=25):
        f, meta = sample_task(self.rng)
        xs, ys = sample_points(self.rng, f, k_support)
        xq, yq = sample_points(self.rng, f, k_query)
        return (xs, ys), (xq, yq), f, meta
