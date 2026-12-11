"""Split conformal calibration for RUL prediction intervals.

Idea: take a CALIBRATION set (engines the model never trained on, and not used for early stopping),
measure how wrong the intervals are there, and widen (or shrink) them by exactly the amount needed so
that new data is covered 1 - alpha of the time. No assumption about the model is needed.

    q = conformal_gaussian(y_cal, mean_cal, std_cal, alpha=0.10)
    lower, upper = apply_gaussian(mean_test, std_test, q)          # for Gaussian / ensemble models

    q = conformal_cqr(y_cal, lower_cal, upper_cal, alpha=0.10)
    lower, upper = apply_cqr(lower_test, upper_test, q)            # for quantile (pinball) models
"""
import numpy as np


def _quantile(scores, alpha):
    """The ceil((n+1)(1-alpha))-th smallest score (the standard finite-sample conformal quantile)."""
    scores = np.sort(np.asarray(scores, dtype=float))
    n = len(scores)
    k = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    return float(scores[k - 1])


def conformal_gaussian(y_cal, mean_cal, std_cal, alpha=0.10):
    """Scale factor q: the interval mean +/- q*std then covers 1-alpha of new points."""
    scores = np.abs(np.asarray(y_cal) - np.asarray(mean_cal)) / np.maximum(np.asarray(std_cal), 1e-6)
    return _quantile(scores, alpha)


def apply_gaussian(mean, std, q):
    mean, std = np.asarray(mean), np.asarray(std)
    return mean - q * std, mean + q * std


def conformal_cqr(y_cal, lower_cal, upper_cal, alpha=0.10):
    """Shift q (in cycles) for quantile models (conformalised quantile regression).
    q > 0 widens the interval on both sides, q < 0 shrinks it."""
    y_cal = np.asarray(y_cal)
    scores = np.maximum(np.asarray(lower_cal) - y_cal, y_cal - np.asarray(upper_cal))
    return _quantile(scores, alpha)


def apply_cqr(lower, upper, q):
    return np.asarray(lower) - q, np.asarray(upper) + q


def engine_masks(units, frac=0.5, seed=42):
    """Split WINDOWS into two groups by ENGINE (never by window), for example:
    group A for early stopping, group B for conformal calibration.
    Returns two boolean masks (a, b) over the windows."""
    units = np.asarray(units)
    ids = np.array(sorted(set(units.tolist())))
    np.random.default_rng(seed).shuffle(ids)
    n_a = int(round(len(ids) * frac))
    a_ids = set(ids[:n_a].tolist())
    a = np.array([u in a_ids for u in units.tolist()])
    return a, ~a
