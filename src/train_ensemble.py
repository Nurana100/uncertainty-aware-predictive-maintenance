"""Deep ensemble of Gaussian TCNs.

For each subset and each outer seed s, train M = 5 Gaussian TCNs with seeds 100*s + m (m = 0..4).
Each member is trained exactly like gaussian_tcn (train_gaussian.train: early stopping on validation
half A only). The members are combined as an equal-weight Gaussian mixture (combine_gaussians), so
disagreement between them adds to the predicted std. 90% interval: mean +/- 1.645 std.

Saved in cycles, test set and ALL validation windows:
    runs/gaussian_ensemble/<FD>_seed<s>(_val).npz     all 5 members
    runs/gaussian_ensemble3/<FD>_seed<s>(_val).npz    the first 3 members (ensemble-size ablation)

    python src/train_ensemble.py                          # FD001-FD004, outer seeds 42 43 44
    python src/train_ensemble.py FD001 --seeds 42 --epochs 30
"""
import argparse

import numpy as np

from data import SUBSETS, prepare
from ensemble import combine_gaussians
from train_gaussian import predict, save_gaussian, train

OUTER_SEEDS = [42, 43, 44]
M = 5
SIZES = {3: "gaussian_ensemble3", 5: "gaussian_ensemble"}


def member_seeds(s, m=M):
    return [100 * s + i for i in range(m)]


def run(fd, seed=42, epochs=30, batch=256, d=None):
    d = prepare(fd) if d is None else d
    preds = {"test": ([], []), "val": ([], [])}            # split -> (means, stds), each (M, N) in cycles
    for ms in member_seeds(seed):
        model = train(d, ms, epochs, batch, tag=f"{fd} outer seed {seed} member seed {ms}")
        for split, X in (("test", d["Xte"]), ("val", d["Xva"])):
            mean, std = predict(model, X)
            preds[split][0].append(mean)
            preds[split][1].append(std)

    for k, name in SIZES.items():
        mt, st = combine_gaussians(np.array(preds["test"][0][:k]), np.array(preds["test"][1][:k]))
        mv, sv = combine_gaussians(np.array(preds["val"][0][:k]), np.array(preds["val"][1][:k]))
        save_gaussian(name, fd, seed, d, mt, st, mv, sv)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("subsets", nargs="*", default=SUBSETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=OUTER_SEEDS, help="outer seeds")
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    for fd in a.subsets:
        d = prepare(fd)
        for seed in a.seeds:
            run(fd, seed, a.epochs, d=d)
