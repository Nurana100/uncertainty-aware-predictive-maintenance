"""Quantile TCN: the network predicts the 5th, 50th and 95th percentile of the RUL (pinball loss).

    python src/train_quantile.py                         # FD001-FD004, seeds 42-46
    python src/train_quantile.py FD001 --seeds 42 --epochs 30

lower = 5th, mean = 50th (median), upper = 95th percentile, so [lower, upper] is a 90% interval
(the same nominal level as the Gaussian models); no std.
Early stopping uses validation half A only (engine_masks(d["uva"], 0.5, seed=42)); half B is kept
for conformal calibration (src/calibrate.py).

Predictions are saved in cycles with save_run, for the test set and for ALL validation windows:
    runs/quantile_tcn/<FD>_seed<S>.npz  and  runs/quantile_tcn/<FD>_seed<S>_val.npz
"""
import argparse
import copy

import numpy as np
import torch

from conformal import engine_masks
from data import RUL_CAP, SUBSETS, prepare
from runio import save_run
from train_point import TCN
from uncertainty import pinball

QS = (0.05, 0.5, 0.95)
SEEDS = [42, 43, 44, 45, 46]
SPLIT_SEED = 42          # the same early-stopping / calibration halves for every model and seed
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def quantile_loss(out, y):
    """out: (batch, 3) = [q05, q50, q95]; sum of the three pinball losses."""
    return sum(pinball(out[:, i], y, q) for i, q in enumerate(QS))


def raw_output(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X).to(DEVICE)).cpu().numpy()


def to_cycles(out):
    """Sort the quantiles (so they never cross) and convert to cycles: mean (=median), lower, upper."""
    out = np.sort(out, axis=1) * RUL_CAP
    return out[:, 1], out[:, 0], out[:, 2]


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def train(d, seed, epochs=30, batch=256, tag=""):
    """Train one quantile TCN; early stopping on validation half A only. Returns the best model."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    a, _ = engine_masks(d["uva"], 0.5, seed=SPLIT_SEED)
    Xa, ya = d["Xva"][a], d["yva"][a]
    ya_t = torch.from_numpy(ya / RUL_CAP)
    model = TCN(d["Xtr"].shape[2], n_out=3).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    X, y = torch.from_numpy(d["Xtr"]).to(DEVICE), torch.from_numpy(d["ytr"] / RUL_CAP).to(DEVICE)

    best, best_state = np.inf, None
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = quantile_loss(model(X[idx]), y[idx])
            loss.backward()
            opt.step()

        out = raw_output(model, Xa)
        v_loss = quantile_loss(torch.from_numpy(out), ya_t).item()
        if v_loss < best:
            best, best_state = v_loss, copy.deepcopy(model.state_dict())
        if ep % 5 == 0 or ep == 1:
            print(f"{tag} epoch {ep:2d} valA_pinball {v_loss:.4f} valA_rmse {rmse(out[:, 1] * RUL_CAP, ya):.2f}",
                  flush=True)
    model.load_state_dict(best_state)
    return model


def run(fd, seed=42, epochs=30, batch=256, d=None):
    d = prepare(fd) if d is None else d
    model = train(d, seed, epochs, batch, tag=f"{fd} seed {seed}")

    mean, lower, upper = to_cycles(raw_output(model, d["Xte"]))
    save_run("quantile_tcn", fd, seed, y_true=d["yte"], mean=mean, lower=lower, upper=upper, split="test")
    print(f"quantile_tcn {fd} seed {seed} | test_rmse {rmse(mean, d['yte']):.2f} "
          f"| 90% coverage {np.mean((d['yte'] >= lower) & (d['yte'] <= upper)):.2f} "
          f"| mean width {np.mean(upper - lower):.1f}", flush=True)

    mean, lower, upper = to_cycles(raw_output(model, d["Xva"]))
    save_run("quantile_tcn", fd, seed, y_true=d["yva"], mean=mean, lower=lower, upper=upper,
             units=d["uva"], split="val")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("subsets", nargs="*", default=SUBSETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    for fd in a.subsets:
        d = prepare(fd)
        for seed in a.seeds:
            run(fd, seed, a.epochs, d=d)
