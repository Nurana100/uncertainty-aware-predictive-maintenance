"""One-shot maintenance decision at the cut-off point of each engine.

At the cut-off we have a prediction of the remaining useful life (RUL) and must choose:
  * SERVICE now ............ cost C_s
  * WAIT until the next inspection, h cycles later ... cost C_f if the engine fails
                            within h cycles (true RUL <= h), otherwise 0

If the predictive distribution is right, the best rule is simple:
    service  if  P(RUL <= h) > C_s / C_f
so the more expensive a breakdown is, the earlier we should service.

Inputs are prediction files (see runio.py / the team's file format):
    VALIDATION: runs/<model>/<FD>_seed<S>_val.npz   (every validation window; used to TUNE thresholds)
    TEST:       runs/<model>/<FD>_seed<S>.npz       (one window per test engine; used for the FINAL numbers)
Arrays: y_true, mean, lower, upper, (std)

Usage:
    python src/decision_cutoff.py --demo
    python src/decision_cutoff.py --model gaussian_tcn --subset FD001 --seed 42 --h 30
"""
import argparse
import math
import os

import numpy as np
import pandas as pd

RATIOS = (2, 5, 10, 20)


def prob_fail(mean, std, h):
    """P(RUL <= h) for a Gaussian predictive distribution."""
    z = (h - np.asarray(mean)) / np.maximum(np.asarray(std), 1e-6)
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def cost(y_true, service, C_s, C_f, h):
    """Mean cost per engine. `service` is a boolean array (True = service now)."""
    fails = np.asarray(y_true) <= h
    return float(np.mean(np.where(service, C_s, np.where(fails, C_f, 0.0))))


def oracle_cost(y_true, C_s, C_f, h):
    """Lower bound: knows the truth and services exactly the engines that would fail."""
    fails = np.asarray(y_true) <= h
    return float(np.mean(np.where(fails, min(C_s, C_f), 0.0)))


def tune_threshold(values, y_val, C_s, C_f, h, grid=None):
    """Best t for the rule 'service if value <= t', chosen on VALIDATION data only."""
    grid = np.arange(0.0, 131.0, 1.0) if grid is None else grid
    costs = [cost(y_val, values <= t, C_s, C_f, h) for t in grid]
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i])


def evaluate_policies(val, test, C_s, C_f, h):
    """Final test cost of every policy. Thresholds are tuned on `val`, never on `test`."""
    y = test["y_true"]
    out = {"oracle": oracle_cost(y, C_s, C_f, h),
           "never_service": cost(y, np.zeros(len(y), bool), C_s, C_f, h),
           "always_service": cost(y, np.ones(len(y), bool), C_s, C_f, h)}

    t, _ = tune_threshold(val["mean"], val["y_true"], C_s, C_f, h)
    out["point_threshold"] = cost(y, test["mean"] <= t, C_s, C_f, h)

    if np.isfinite(val["lower"]).all() and np.isfinite(test["lower"]).all():
        t, _ = tune_threshold(val["lower"], val["y_true"], C_s, C_f, h)
        out["lower_quantile_threshold"] = cost(y, test["lower"] <= t, C_s, C_f, h)

    if "std" in test and "std" in val:
        p = prob_fail(test["mean"], test["std"], h)
        out["probability_rule"] = cost(y, p > C_s / C_f, C_s, C_f, h)   # no tuning needed
    return out


def sweep(val, test, h=30, ratios=RATIOS, C_s=1.0):
    rows = []
    for r in ratios:
        for policy, c in evaluate_policies(val, test, C_s, C_s * r, h).items():
            rows.append(dict(ratio=r, policy=policy, cost=c, h=h))
    return pd.DataFrame(rows)


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def demo_data(n_val=4000, n_test=250, seed=0):
    """FAKE predictions, only for trying the code.
    The truth is drawn AROUND the prediction (y ~ N(mean, std)) and each engine has its own
    uncertainty (std between 4 and 30), so the predicted distribution is exactly right and the
    uncertainty carries information that the mean alone does not."""
    rng = np.random.default_rng(seed)

    def make(n):
        mean = rng.uniform(0, 125, n)
        sd = rng.uniform(4, 30, n)
        y = np.clip(mean + rng.normal(0, sd), 0, 125)
        return dict(y_true=y, mean=mean, lower=mean - 1.645 * sd, upper=mean + 1.645 * sd, std=sd)
    return make(n_val), make(n_test)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--model", default="gaussian_tcn")
    ap.add_argument("--subset", default="FD001")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--h", type=int, default=30)
    ap.add_argument("--runs-dir", default="runs")
    a = ap.parse_args()

    if a.demo:
        val, test = demo_data()
        name = "DEMO (fake predictions)"
    else:
        d = os.path.join(a.runs_dir, a.model)
        val = load(os.path.join(d, f"{a.subset}_seed{a.seed}_val.npz"))
        test = load(os.path.join(d, f"{a.subset}_seed{a.seed}.npz"))
        name = f"{a.model} {a.subset} seed {a.seed}"

    df = sweep(val, test, h=a.h)
    print(f"{name}, horizon h={a.h} cycles; cost per engine, C_s = 1\n")
    print(df.pivot(index="policy", columns="ratio", values="cost").round(3).to_string())
    if not a.demo:
        out = os.path.join(a.runs_dir, f"decision_{a.model}_{a.subset}_seed{a.seed}.csv")
        df.to_csv(out, index=False)
        print("\nSaved", out)
