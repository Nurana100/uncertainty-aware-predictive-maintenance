"""ONE way to save predictions, for every model in the team (Models, Uncertainty, ...).

    from runio import save_run
    save_run("gaussian_tcn", "FD001", seed=42, split="test", y_true=..., mean=..., lower=..., upper=..., std=...)
    save_run("gaussian_tcn", "FD001", seed=42, split="val",  y_true=..., mean=..., lower=..., upper=..., std=..., units=d["uva"])

test -> runs/<model>/<FD>_seed<S>.npz       one window per TEST engine  (used for the final numbers)
val  -> runs/<model>/<FD>_seed<S>_val.npz   every VALIDATION window     (used to tune thresholds / calibrate)

All values are in CYCLES (multiply network outputs by 125). Point models leave lower/upper/std out (stored as NaN / absent).
"""
import os

import numpy as np


def save_run(model, subset, seed, y_true, mean, lower=None, upper=None, std=None,
             units=None, split="test", root="runs"):
    if split not in ("test", "val"):
        raise ValueError("split must be 'test' or 'val'")
    y_true, mean = np.asarray(y_true, dtype=float), np.asarray(mean, dtype=float)
    nan = np.full(len(y_true), np.nan)
    arrays = dict(y_true=y_true, mean=mean,
                  lower=nan if lower is None else np.asarray(lower, dtype=float),
                  upper=nan if upper is None else np.asarray(upper, dtype=float),
                  subset=subset)
    if std is not None:
        arrays["std"] = np.asarray(std, dtype=float)
    if units is not None:
        arrays["units"] = np.asarray(units)
    for k in ("lower", "upper", "mean"):
        if len(arrays[k]) != len(y_true):
            raise ValueError(f"{k} has {len(arrays[k])} values but y_true has {len(y_true)}")
    path = os.path.join(root, model, f"{subset}_seed{seed}{'' if split == 'test' else '_val'}.npz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **arrays)
    return path
