import numpy as np
import pytest
from data import prepare, SUBSETS, WINDOW, RUL_CAP, SENSORS

TEST_ENGINES = {"FD001": 100, "FD002": 259, "FD003": 100, "FD004": 248}


@pytest.fixture(scope="module", params=SUBSETS)
def d(request):
    return prepare(request.param)


def test_no_engine_in_both_splits(d):
    assert set(d["tr_units"]).isdisjoint(set(d["va_units"]))
    assert set(d["utr"]).isdisjoint(set(d["uva"]))


def test_window_shapes(d):
    for k in ("Xtr", "Xva", "Xte"):
        assert d[k].shape[1:] == (WINDOW, len(SENSORS))
    assert len(d["Xtr"]) == len(d["ytr"]) == len(d["utr"])


def test_one_test_window_per_engine(d):
    assert len(d["Xte"]) == len(d["yte"]) == TEST_ENGINES[d["fd"]]


def test_rul_labels_in_range(d):
    assert d["ytr"].min() >= 0 and d["ytr"].max() <= RUL_CAP
    assert d["yte"].max() <= RUL_CAP <= d["yte_raw"].max() or d["yte_raw"].max() <= RUL_CAP


def test_no_nans(d):
    for k in ("Xtr", "Xva", "Xte"):
        assert np.isfinite(d[k]).all()


def test_scaling_is_roughly_standardised_on_train(d):
    assert np.abs(d["Xtr"].mean(axis=(0, 1))).max() < 0.25


def test_split_is_deterministic():
    a, b = prepare("FD001"), prepare("FD001")
    assert (a["tr_units"] == b["tr_units"]).all()