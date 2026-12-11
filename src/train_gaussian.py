"""Gaussian TCN: the network predicts a mean and a log-variance for every window (Gaussian NLL loss).

    python src/train_gaussian.py                         # FD001-FD004, seeds 42-46
    python src/train_gaussian.py FD001                   # one subset, seeds 42-46
    python src/train_gaussian.py FD001 --seeds 42 --epochs 30

The validation engines are split in two halves with engine_masks(d["uva"], 0.5, seed=42):
half A is used for early stopping, half B is never looked at here and is kept for conformal
calibration (src/calibrate.py), so the calibration data cannot influence model selection.

Predictions are saved in cycles with save_run, for the test set and for ALL validation windows:
    runs/gaussian_tcn/<FD>_seed<S>.npz  and  runs/gaussian_tcn/<FD>_seed<S>_val.npz
"""
import argparse
import copy

import numpy as np
import torch

from conformal import engine_masks
from data import RUL_CAP, SUBSETS, prepare
from runio import save_run
from train_point import TCN
from uncertainty import Z90, gaussian_nll

SEEDS = [42, 43, 44, 45, 46]
SPLIT_SEED = 42          # the same early-stopping / calibration halves for every model and seed
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def raw_output(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X).to(DEVICE)).cpu().numpy()


def predict(model, X):
    """Mean and std in cycles."""
    out = raw_output(model, X)
    return out[:, 0] * RUL_CAP, np.exp(0.5 * out[:, 1]) * RUL_CAP


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def train(d, seed, epochs=30, batch=256, tag=""):
    """Train one Gaussian TCN; early stopping on validation half A only. Returns the best model."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    a, _ = engine_masks(d["uva"], 0.5, seed=SPLIT_SEED)
    Xa, ya = d["Xva"][a], d["yva"][a]
    ya_t = torch.from_numpy(ya / RUL_CAP)
    model = TCN(d["Xtr"].shape[2], n_out=2).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    X, y = torch.from_numpy(d["Xtr"]).to(DEVICE), torch.from_numpy(d["ytr"] / RUL_CAP).to(DEVICE)

    best, best_state = np.inf, None
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = gaussian_nll(model(X[idx]), y[idx])
            loss.backward()
            opt.step()

        out = raw_output(model, Xa)
        v_nll = gaussian_nll(torch.from_numpy(out), ya_t).item()
        if v_nll < best:
            best, best_state = v_nll, copy.deepcopy(model.state_dict())
        if ep % 5 == 0 or ep == 1:
            print(f"{tag} epoch {ep:2d} valA_nll {v_nll:.3f} valA_rmse {rmse(out[:, 0] * RUL_CAP, ya):.2f}",
                  flush=True)
    model.load_state_dict(best_state)
    return model


def save_gaussian(name, fd, seed, d, mean_t, std_t, mean_v, std_v):
    """Save test and validation predictions (in cycles) with the 90% interval mean +/- 1.645 std."""
    save_run(name, fd, seed, y_true=d["yte"], mean=mean_t, lower=mean_t - Z90 * std_t,
             upper=mean_t + Z90 * std_t, std=std_t, split="test")
    save_run(name, fd, seed, y_true=d["yva"], mean=mean_v, lower=mean_v - Z90 * std_v,
             upper=mean_v + Z90 * std_v, std=std_v, units=d["uva"], split="val")
    lo, hi = mean_t - Z90 * std_t, mean_t + Z90 * std_t
    print(f"{name} {fd} seed {seed} | test_rmse {rmse(mean_t, d['yte']):.2f} "
          f"| 90% coverage {np.mean((d['yte'] >= lo) & (d['yte'] <= hi)):.2f} "
          f"| mean width {np.mean(hi - lo):.1f}", flush=True)


def run(fd, seed=42, epochs=30, batch=256, d=None):
    d = prepare(fd) if d is None else d
    model = train(d, seed, epochs, batch, tag=f"{fd} seed {seed}")
    save_gaussian("gaussian_tcn", fd, seed, d, *predict(model, d["Xte"]), *predict(model, d["Xva"]))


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
