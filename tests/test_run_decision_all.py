import numpy as np

from decision_cutoff import demo_data
from run_decision_all import find_runs, run_all, summarize


def _write(root, model, fd, seed, data, val):
    d = root / model
    d.mkdir(parents=True, exist_ok=True)
    name = f"{fd}_seed{seed}{'_val' if val else ''}.npz"
    np.savez(d / name, subset=fd, **data)


def test_run_all_collects_and_skips(tmp_path):
    val, test = demo_data(n_val=1500, n_test=300, seed=0)
    for seed in (1, 2):
        _write(tmp_path, "gaussian_tcn", "FD001", seed, test, val=False)
        _write(tmp_path, "gaussian_tcn", "FD001", seed, val, val=True)
    _write(tmp_path, "point_tcn", "FD002", 1, test, val=False)           # no validation file -> skipped

    assert len(find_runs(str(tmp_path))) == 3                              # *_val.npz files are not runs
    df, skipped = run_all(str(tmp_path), hs=(15, 30))
    assert skipped == ["point_tcn FD002 seed 1"]
    assert set(df["model"]) == {"gaussian_tcn"} and set(df["h"]) == {15, 30}
    assert set(df["seed"]) == {1, 2}

    s = summarize(df)
    assert (s["seeds"] == 2).all()
    assert {"oracle", "probability_rule", "point_threshold"} <= set(s["policy"])


def test_nothing_found_returns_none(tmp_path):
    df, skipped = run_all(str(tmp_path / "nope"))
    assert df is None and skipped == []
