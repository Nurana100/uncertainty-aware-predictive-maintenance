import numpy as np
from data import prepare

RUL_CAP = 125


def simulate(units, y, mean, lower, policy, C_s, C_f, waste):
    """Mean cost per engine. policy(mean, lower) -> True means 'service now'.
    waste = cost per cycle of useful life thrown away by servicing early."""
    costs = []
    for u in np.unique(units):
        idx = np.where(units == u)[0]               # windows in time order
        cost = C_f                                  # fails unless serviced first
        for i in idx:
            if y[i] > 0 and policy(mean[i], lower[i]):
                cost = C_s + waste * y[i]
                break
        costs.append(cost)
    return float(np.mean(costs))


def sweep(units, y, mean, lower, make_policy, C_s, C_f, waste, thresholds=range(0, 130, 5)):
    res = [(t, simulate(units, y, mean, lower, make_policy(t), C_s, C_f, waste)) for t in thresholds]
    return min(res, key=lambda r: r[1])             # (best threshold, cost)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    d = prepare("FD001")
    units, y = d["uva"], d["yva"]
    # FAKE predictions: truth plus noise that grows with RUL
    sd = 5 + 0.15 * y
    mean = y + rng.normal(0, sd)
    lower = mean - 1.645 * sd
    waste = 1.0 / RUL_CAP                           # assumption: servicing at RUL=125 wastes one extra C_s
    for ratio in (2, 5, 10, 20):
        C_s, C_f = 1.0, float(ratio)
        p = sweep(units, y, mean, lower, lambda t: (lambda m, l: m <= t), C_s, C_f, waste)
        q = sweep(units, y, mean, lower, lambda t: (lambda m, l: l <= t), C_s, C_f, waste)
        print(f"C_f/C_s={ratio:2d}  point: thr={p[0]:3d} cost={p[1]:.3f} | lower-quantile: thr={q[0]:3d} cost={q[1]:.3f}")
