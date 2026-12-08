import os

import numpy as np

from calibrate import calibrate, calibrate_model, load
from conformal import engine_masks
from runio import save_run


def _fake_gaussian(rng, n_units, per_unit, claimed=5.0, true=10.0):
    """An over-confident Gaussian model: it claims std 5, the real error std is 10."""
    units = np.repeat(np.arange(1, n_units + 1), per_unit)
    mean = rng.uniform(0, 125, len(units))
    y = mean + rng.normal(0, true, len(units))
    std = np.full(len(units), claimed)
    return dict(y_true=y, mean=mean, lower=mean - 1.645 * std, upper=mean + 1.645 * std, std=std, units=units)


def _write(root, model, run, split):
    return save_run(model, "FD001", 42, y_true=run["y_true"], mean=run["mean"], lower=run["lower"],
                    upper=run["upper"], std=run.get("std"), units=run.get("units") if split == "val" else None,
                    split=split, root=root)


def _cov(r):
    return np.mean((r["y_true"] >= r["lower"]) & (r["y_true"] <= r["upper"]))


def test_gaussian_calibration_fixes_coverage_and_rescales_std():
    rng = np.random.default_rng(0)
    val, test = _fake_gaussian(rng, 40, 50), _fake_gaussian(rng, 400, 50)
    q, test_c, val_c, _, _ = calibrate(val, test)
    assert _cov(test) < 0.70
    assert 0.88 <= _cov(test_c) <= 0.92
    assert q > 1.645
    # the saved std is consistent with the calibrated interval: mean +/- 1.645 * std
    assert np.allclose(test_c["upper"], test_c["mean"] + 1.645 * test_c["std"])
    assert np.allclose(val_c["lower"], val_c["mean"] - 1.645 * val_c["std"])


def test_q_only_depends_on_validation_half_b():
    rng = np.random.default_rng(1)
    val, test = _fake_gaussian(rng, 40, 50), _fake_gaussian(rng, 100, 1)
    q1 = calibrate(val, test)[0]
    a, _ = engine_masks(val["units"], 0.5, seed=42)
    spoiled = dict(val, y_true=np.where(a, 1e6, val["y_true"]))    # garbage on half A only
    assert calibrate(spoiled, test)[0] == q1


def test_quantile_runs_use_cqr_and_keep_no_std():
    rng = np.random.default_rng(2)
    g = _fake_gaussian(rng, 40, 50)
    val = {k: g[k] for k in ("y_true", "mean", "units")}
    val["lower"], val["upper"] = g["mean"] - 5, g["mean"] + 5
    q, test_c, _, _, _ = calibrate(val, {k: v for k, v in val.items() if k != "units"})
    assert q > 0 and "std" not in test_c
    assert np.allclose(test_c["upper"] - test_c["lower"], 10 + 2 * q)


def test_calibrate_model_writes_conformal_files(tmp_path):
    rng = np.random.default_rng(3)
    root = str(tmp_path)
    _write(root, "gaussian_tcn", _fake_gaussian(rng, 100, 1), "test")
    _write(root, "gaussian_tcn", _fake_gaussian(rng, 40, 50), "val")
    rows = calibrate_model("gaussian_tcn", root=root)
    assert len(rows) == 1 and rows[0]["cov_cal"] > rows[0]["cov_raw"]
    test_c = load(os.path.join(root, "gaussian_tcn_conformal", "FD001_seed42.npz"))
    val_c = load(os.path.join(root, "gaussian_tcn_conformal", "FD001_seed42_val.npz"))
    assert "std" in test_c and "units" not in test_c
    assert "units" in val_c and len(val_c["y_true"]) == 2000
