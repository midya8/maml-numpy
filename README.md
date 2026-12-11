# maml-numpy

Model-agnostic meta-learning, from scratch, in pure NumPy. No PyTorch, no
JAX: a small hand-written MLP, the MAML inner loop, and the full
second-order meta-gradient built from finite-difference Hessian-vector
products. Trained on the classic sinusoid few-shot regression task, with
the control arm that shows what meta-learning actually buys.

```text
20,000 meta steps | meta batch 4 | 10 inner SGD steps at alpha 0.01
test MSE after adaptation, 200 held-out tasks, 5-shot:
  pretrained control   3.57 mean  (2.02 median)  adaptation does not help
  first-order MAML     0.26 mean  (0.15 median)
  second-order MAML    0.21 mean  (0.08 median)
```

## The idea in one paragraph

MAML learns an initialization such that a few gradient steps on a new
task reach low loss. Training computes the gradient of the
post-adaptation loss with respect to the initial parameters, which
requires backpropagating *through* the inner SGD updates. Each inner step
has Jacobian `I - alpha*H`, so the chain needs Hessian-vector products.
This repo computes each one with a central difference of the inner-loss
gradient, which keeps every step hand-written NumPy and still gives the
true second-order gradient, verified against finite differences of the
whole meta-objective in the tests.

## Results

Adaptation curves and per-task final MSE (same 200 held-out tasks, same
10-step inner schedule for all three inits):

![results](assets/figure.png)

Three things worth knowing:

- The control cannot adapt. Fitting the average of the task distribution
  leaves an init that, given 5 points from a new task, barely moves the
  needle: 3.53 before adaptation, 3.57 after. Its best move on new data
  is to overfit the support set.
- Second order wins, but modestly on the mean and clearly on the median
  (0.08 vs 0.15). The mean gap is muted by a heavy tail: a few tasks with
  large amplitude and unlucky support points stay hard for every init.
- The net is tanh on purpose. With ReLU units, the finite-difference
  Hessian-vector products step across kinks whenever a pre-activation
  sits within the perturbation of zero, and the resulting garbage
  curvature sent the meta-gradient norms to 1e11 and the training loss
  upward within a few hundred steps. Smooth activations fix it; the
  divergence rate (measured over 200 random tasks) went from 8.5 percent
  to zero.

## Quickstart

```bash
pip install -e ".[dev]"

# run the tests (gradient checks, inner-loop, meta-gradient)
python -m pytest tests/ -q

# train the three inits and evaluate adaptation (~5 CPU-minutes)
python experiments/run_experiments.py

# rebuild the figure from results.json
python experiments/make_figure.py
```

```python
from maml import TaskSampler, init_mlp, meta_train, eval_mean_loss

sampler = TaskSampler(seed=0)
theta, history = meta_train(
    init_mlp(hidden=40, rng=6), sampler, n_steps=20000,
    alpha=0.01, inner_steps=10, meta_batch=4, second_order=True,
)

# adapt to a new task and score it
mean_final, curve, finals = eval_mean_loss(
    theta, TaskSampler(seed=99), n_tasks=200, record_curve=True,
)
```

## What is in the box

- `maml/model.py`: a two-tanh-layer MLP with hand-written forward and
  backward passes for the mean squared error.
- `maml/tasks.py`: the sinusoid task distribution, amplitude in
  [0.1, 5.0], phase in [0, pi], support and query splits per task.
- `maml/maml.py`: the inner loop, the second-order meta-gradient through
  the chain of `(I - alpha*H)` factors, first-order mode, Adam, the
  no-inner-loop control, and the evaluation loop that records
  adaptation curves.
- `tests/`: eight tests, including a finite-difference check of the full
  meta-objective gradient and a direct check that a Hessian-vector
  product matches a second difference of the gradient.
- `experiments/`: the training and evaluation script that produced
  `results.json`, and the figure script.

The run above took about 5 CPU-minutes (the second-order arm is most of
it; each meta step walks ten inner steps and two gradient evaluations per
Hessian-vector product). Everything is deterministic given seeds.
