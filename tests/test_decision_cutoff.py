import numpy as np

from decision_cutoff import (cost, demo_data, evaluate_policies, oracle_cost, prob_fail,
                             sweep, tune_threshold)


def test_cost_hand_check():
    y = np.array([10.0, 50.0])                      # engine 0 fails within h=30, engine 1 does not
    assert cost(y, np.array([False, False]), C_s=1, C_f=5, h=30) == 2.5
    assert cost(y, np.array([True, False]), C_s=1, C_f=5, h=30) == 0.5
    assert cost(y, np.array([True, True]), C_s=1, C_f=5, h=30) == 1.0


def test_prob_fail_is_half_at_the_horizon():
    assert abs(float(prob_fail(30.0, 10.0, 30)) - 0.5) < 1e-9
    assert float(prob_fail(100.0, 5.0, 30)) < 1e-6
    assert float(prob_fail(0.0, 5.0, 30)) > 1 - 1e-6


def test_perfect_predictor_reaches_oracle():
    y = np.random.default_rng(0).uniform(0, 125, 5000)
    t, c = tune_threshold(y, y, C_s=1.0, C_f=10.0, h=30)
    assert abs(c - oracle_cost(y, 1.0, 10.0, 30)) < 1e-9


def test_oracle_is_a_lower_bound():
    val, test = demo_data(n_val=3000, n_test=3000, seed=3)
    for ratio in (2, 10, 20):
        out = evaluate_policies(val, test, 1.0, float(ratio), 30)
        assert all(out["oracle"] <= v + 1e-12 for v in out.values())


def test_probability_rule_wins_when_uncertainty_is_informative():
    val, test = demo_data(n_val=20000, n_test=40000, seed=1)
    out = evaluate_policies(val, test, 1.0, 20.0, 30)
    assert out["probability_rule"] < out["point_threshold"] - 0.02


def test_sweep_shape():
    val, test = demo_data(n_val=2000, n_test=2000, seed=0)
    df = sweep(val, test, h=30)
    assert set(df["ratio"]) == {2, 5, 10, 20}
    assert {"oracle", "point_threshold", "probability_rule"} <= set(df["policy"])
