import os

import numpy as np

from conformal import (apply_cqr, apply_gaussian, conformal_cqr, conformal_gaussian,
                       engine_masks)
from ensemble import combine_gaussians
from runio import save_run


def _coverage(y, lo, hi):
    return float(np.mean((y >= lo) & (y <= hi)))


def test_conformal_gaussian_fixes_an_overconfident_model():
    rng = np.random.default_rng(0)
    mean_c, mean_t = rng.uniform(0, 125, 1000), rng.uniform(0, 125, 20000)
    y_c, y_t = mean_c + rng.normal(0, 10, 1000), mean_t + rng.normal(0, 10, 20000)
    std_c, std_t = np.full(1000, 5.0), np.full(20000, 5.0)          # claims 5, truth is 10
    raw = _coverage(y_t, mean_t - 1.645 * std_t, mean_t + 1.645 * std_t)
    q = conformal_gaussian(y_c, mean_c, std_c, alpha=0.10)
    lo, hi = apply_gaussian(mean_t, std_t, q)
    assert raw < 0.70
    assert 0.88 <= _coverage(y_t, lo, hi) <= 0.92


def test_conformal_cqr_fixes_too_narrow_quantile_intervals():
    rng = np.random.default_rng(1)
    mean_c, mean_t = rng.uniform(0, 125, 1000), rng.uniform(0, 125, 20000)
    y_c, y_t = mean_c + rng.normal(0, 10, 1000), mean_t + rng.normal(0, 10, 20000)
    q = conformal_cqr(y_c, mean_c - 5, mean_c + 5, alpha=0.10)
    lo, hi = apply_cqr(mean_t - 5, mean_t + 5, q)
    assert q > 0
    assert 0.88 <= _coverage(y_t, lo, hi) <= 0.92


def test_conformal_can_also_shrink_intervals_that_are_too_wide():
    rng = np.random.default_rng(2)
    mean_c, mean_t = rng.uniform(0, 125, 1000), rng.uniform(0, 125, 20000)
    y_c, y_t = mean_c + rng.normal(0, 5, 1000), mean_t + rng.normal(0, 5, 20000)
    q = conformal_cqr(y_c, mean_c - 30, mean_c + 30, alpha=0.10)
    lo, hi = apply_cqr(mean_t - 30, mean_t + 30, q)
    assert q < 0
    assert 0.88 <= _coverage(y_t, lo, hi) <= 0.92


def test_engine_masks_split_by_engine():
    units = np.repeat(np.arange(20), 7)                  # 20 engines, 7 windows each
    a, b = engine_masks(units, frac=0.5, seed=0)
    assert not (a & b).any() and (a | b).all()
    assert set(units[a]).isdisjoint(set(units[b]))
    assert len(set(units[a])) == 10


def test_ensemble_mixture_moments():
    mean, std = combine_gaussians(np.array([[0.0], [2.0]]), np.array([[1.0], [1.0]]))
    assert abs(mean[0] - 1.0) < 1e-12
    assert abs(std[0] - np.sqrt(2.0)) < 1e-12            # mean(1+0, 1+4) - 1 = 2
    m, s = combine_gaussians(np.array([[5.0], [5.0], [5.0]]), np.array([[3.0], [3.0], [3.0]]))
    assert abs(m[0] - 5.0) < 1e-12 and abs(s[0] - 3.0) < 1e-9   # identical members change nothing


def test_save_run_paths_and_contents(tmp_path):
    y = np.arange(5.0)
    p1 = save_run("gaussian_tcn", "FD001", 42, y, y, y - 1, y + 1, std=np.ones(5), root=str(tmp_path))
    p2 = save_run("gaussian_tcn", "FD001", 42, y, y, split="val", units=np.arange(5), root=str(tmp_path))
    assert os.path.basename(p1) == "FD001_seed42.npz"
    assert os.path.basename(p2) == "FD001_seed42_val.npz"
    z = np.load(p1)
    assert set(z.files) == {"y_true", "mean", "lower", "upper", "subset", "std"}
    assert str(z["subset"]) == "FD001"
    z2 = np.load(p2)
    assert np.isnan(z2["lower"]).all() and "units" in z2.files
