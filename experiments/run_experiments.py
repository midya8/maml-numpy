"""Train three inits on the sinusoid task distribution and compare how
fast each one adapts to held-out tasks.

- control: fit the average of sampled tasks directly (no inner loop)
- fomaml: MAML with the first-order approximation
- maml: MAML with the full second-order meta-gradient

All three use the same optimizer, step budget and task stream.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from maml import (TaskSampler, control_train, eval_mean_loss, init_mlp,
                  meta_train)

HIDDEN = 40
ALPHA = 0.01
INNER_STEPS = 10
META_BATCH = 4
STEPS = 20000
META_LR = 1e-3


def train_all():
    train = TaskSampler(seed=21)
    out = {}
    t0 = time.time()
    theta_c, _ = control_train(n_steps=STEPS, sampler=train,
                               meta_batch=META_BATCH, meta_lr=META_LR,
                               log_every=0)
    out["control_time_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    theta_f, _ = meta_train(init_mlp(hidden=HIDDEN, rng=6), train,
                            n_steps=STEPS, alpha=ALPHA,
                            inner_steps=INNER_STEPS, meta_batch=META_BATCH,
                            meta_lr=META_LR, second_order=False, log_every=0)
    out["fomaml_time_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    theta_m, _ = meta_train(init_mlp(hidden=HIDDEN, rng=6), train,
                            n_steps=STEPS, alpha=ALPHA,
                            inner_steps=INNER_STEPS, meta_batch=META_BATCH,
                            meta_lr=META_LR, second_order=True, log_every=0)
    out["maml_time_s"] = round(time.time() - t0, 1)
    return theta_c, theta_f, theta_m, out


def eval_all(theta_c, theta_f, theta_m):
    ev = TaskSampler(seed=99)
    res = {}
    for name, theta in (("control", theta_c), ("fomaml", theta_f),
                        ("maml", theta_m)):
        mean, curve_mean, finals = eval_mean_loss(
            theta, ev, n_tasks=200, alpha=ALPHA, steps=INNER_STEPS,
            record_curve=True)
        starts_mean = curve_mean[0]
        res[name] = {
            "curve_mean": [round(float(x), 5) for x in curve_mean],
            "final_mean": round(float(finals.mean()), 5),
            "final_std": round(float(finals.std()), 5),
            "final_median": round(float(np.median(finals)), 5),
            "finals": [round(float(x), 4) for x in finals],
            "start_mean": round(float(starts_mean), 5),
        }
    return res


def main():
    theta_c, theta_f, theta_m, times = train_all()
    evals = eval_all(theta_c, theta_f, theta_m)
    results = {
        "config": {"hidden": HIDDEN, "alpha": ALPHA,
                   "inner_steps": INNER_STEPS, "meta_batch": META_BATCH,
                   "steps": STEPS, "meta_lr": META_LR},
        "train_seconds": times,
        "eval": evals,
    }
    out = Path(__file__).parent / "results.json"
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results["eval"], indent=2))
    print("times", times)


if __name__ == "__main__":
    main()
