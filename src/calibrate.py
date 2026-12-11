"""Split conformal calibration of the saved runs, and the before/after coverage table.

For every saved run of a model (test file + validation file, see runio.py):
  1. a, b = engine_masks(units, 0.5, seed=42): half B are the validation engines that were NOT used
     for early stopping (the training scripts stop on half A);
  2. the conformal quantile q is computed on the windows of half B only (alpha = 0.10, a 90% interval);
  3. q is applied to the test windows and to ALL validation windows (so the decision module can tune
     on them) and the result is saved as <model>_conformal.

Gaussian models (gaussian_tcn, gaussian_ensemble, gaussian_ensemble3): interval mean +/- q * std.
    The saved std is rescaled to q * std / 1.645, so that mean +/- 1.645 * std is the calibrated 90%
    interval and everything that reads std (coverage curve, probability rule) sees the calibrated spread.
Quantile model (quantile_tcn): conformalised quantile regression, interval [lower - q, upper + q], no std.

    python src/calibrate.py                         # every model, subset and seed found in runs/
    python src/calibrate.py --models gaussian_tcn

Writes runs/conformal_coverage.csv (one row per model, subset and seed) and prints a table per subset.
The test set is only read for the final numbers; nothing is tuned on it.
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

from conformal import apply_cqr, apply_gaussian, conformal_cqr, conformal_gaussian, engine_masks
from runio import save_run

MODELS = ["gaussian_tcn", "gaussian_ensemble3", "gaussian_ensemble", "quantile_tcn"]
ALPHA = 0.10
SPLIT_SEED = 42       # must match the training scripts
Z90 = 1.645           # same constant as uncertainty.Z90 (not imported: uncertainty.py needs torch)


def load(path):
    with np.load(path) as z:
        r = {k: z[k] for k in z.files}
    if "unit" in r and "units" not in r:        # files written before runio.py
        r["units"] = r.pop("unit")
    return r


def coverage(r):
    return float(np.mean((r["y_true"] >= r["lower"]) & (r["y_true"] <= r["upper"])))


def width(r):
    return float(np.mean(r["upper"] - r["lower"]))


def select(r, mask):
    return {k: r[k][mask] for k in ("y_true", "mean", "lower", "upper")}


def rmse(r):
    return float(np.sqrt(np.mean((r["mean"] - r["y_true"]) ** 2)))


def calibrate(val, test, alpha=ALPHA):
    """Returns (q, calibrated test, calibrated val, mask a, mask b). q comes from val half B only."""
    a, b = engine_masks(val["units"], 0.5, seed=SPLIT_SEED)
    out = {}
    if "std" in val:
        q = conformal_gaussian(val["y_true"][b], val["mean"][b], val["std"][b], alpha)
        for split, r in (("test", test), ("val", val)):
            lo, hi = apply_gaussian(r["mean"], r["std"], q)
            out[split] = dict(r, lower=lo, upper=hi, std=r["std"] * q / Z90)
    else:
        q = conformal_cqr(val["y_true"][b], val["lower"][b], val["upper"][b], alpha)
        for split, r in (("test", test), ("val", val)):
            lo, hi = apply_cqr(r["lower"], r["upper"], q)
            out[split] = dict(r, lower=lo, upper=hi)
    return q, out["test"], out["val"], a, b


def find_runs(model, root="runs"):
    """(subset, seed, test path, val path) for every run of `model` that has both files."""
    runs = []
    for path in sorted(glob.glob(os.path.join(root, model, "FD00?_seed*.npz"))):
        m = re.fullmatch(r"(FD00\d)_seed(\d+)\.npz", os.path.basename(path))
        val_path = path[:-len(".npz")] + "_val.npz"
        if m and os.path.exists(val_path):
            runs.append((m.group(1), int(m.group(2)), path, val_path))
    return runs


def calibrate_model(model, root="runs", alpha=ALPHA):
    """Calibrate every run of `model`, save <model>_conformal, return one row per run."""
    rows = []
    for fd, seed, test_path, val_path in find_runs(model, root):
        test, val = load(test_path), load(val_path)
        q, test_c, val_c, a, b = calibrate(val, test, alpha)
        for split, r in (("test", test_c), ("val", val_c)):
            save_run(f"{model}_conformal", fd, seed, y_true=r["y_true"], mean=r["mean"],
                     lower=r["lower"], upper=r["upper"], std=r.get("std"),
                     units=r["units"] if split == "val" else None, split=split, root=root)
        rows.append(dict(model=model, subset=fd, seed=seed, q=q, n_cal=int(b.sum()),
                         rmse=rmse(test),
                         cov_raw=coverage(test), cov_cal=coverage(test_c),
                         width_raw=width(test), width_cal=width(test_c),
                         cov_valA_raw=coverage(select(val, a)), cov_valA_cal=coverage(select(val_c, a))))
    return rows


def summary(df):
    """Mean and std over seeds, per subset and model."""
    cols = ["q", "rmse", "cov_raw", "cov_cal", "width_raw", "width_cal", "cov_valA_raw", "cov_valA_cal"]
    g = df.groupby(["subset", "model"], sort=False)
    out = g[cols].mean()
    out["cov_raw_sd"], out["cov_cal_sd"] = g["cov_raw"].std(), g["cov_cal"].std()
    out["n_seeds"] = g.size()
    return out.reset_index()


def print_table(s):
    for fd, t in s.groupby("subset"):
        print(f"\n{fd}: coverage of the 90% interval on the TEST set, mean (sd) over {int(t.n_seeds.max())} seeds")
        print(f"{'model':20} {'before':>14} {'after':>14} {'width before':>13} {'width after':>12} "
              f"{'q':>6} {'valA after':>11}")
        for _, r in t.iterrows():
            print(f"{r.model:20} {r.cov_raw:7.3f} ({r.cov_raw_sd:.3f}) {r.cov_cal:7.3f} ({r.cov_cal_sd:.3f}) "
                  f"{r.width_raw:13.1f} {r.width_cal:12.1f} {r.q:6.2f} {r.cov_valA_cal:11.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--runs-dir", default="runs")
    a = ap.parse_args()
    rows = [r for m in a.models for r in calibrate_model(m, a.runs_dir, a.alpha)]
    if not rows:
        raise SystemExit("no runs with both a test and a validation file found")
    df = pd.DataFrame(rows)
    out = os.path.join(a.runs_dir, "conformal_coverage.csv")
    df.to_csv(out, index=False)
    print_table(summary(df))
    print(f"\nq: Gaussian = multiple of std, quantile = cycles added on each side. "
          f"'valA after' = coverage on validation half A (not used for q).\nSaved {out}")
