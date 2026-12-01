# tests/test_metrics.py
import numpy as np
from metrics import rmse, nasa_score, picp, mean_width

def test_rmse_zero():
    a = np.array([10.0, 20.0]); assert rmse(a, a) == 0

def test_nasa_late_worse_than_early():
    t = np.array([50.0])
    assert nasa_score(t, t + 10) > nasa_score(t, t - 10)

def test_picp_all_inside():
    t = np.array([5.0, 6.0]); assert picp(t, t - 1, t + 1) == 1.0

def test_width():
    assert mean_width(np.array([0.0]), np.array([4.0])) == 4.0
