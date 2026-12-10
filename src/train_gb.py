"""Gradient boosting RUL baseline; shared data split, validation-only by default."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from data import prepare


def features(X):
    """Six summaries per sensor, using only the observed window."""
    X = np.asarray(X, dtype=np.float32)
    t = np.arange(X.shape[1], dtype=np.float32)
    t -= t.mean()
    slope = np.einsum('ntf,t->nf', X, t) / np.sum(t ** 2)
    return np.concatenate([X[:, -1, :], X.mean(axis=1), X.std(axis=1),
                           X.min(axis=1), X.max(axis=1), slope], axis=1)


def metrics(y, pred):
    e = np.asarray(pred, dtype=np.float64).reshape(-1) - np.asarray(y, dtype=np.float64).reshape(-1)
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))),
                nasa_score=float(np.expm1(np.where(e < 0, -e / 13, e / 10)).sum()))


def run(args):
    d = prepare(args.fd)  # default split seed 42; do not pass model seed here
    stem = f'{args.fd}_seed{args.seed}'
    checkpoint = Path('checkpoints/gradient_boosting') / f'{stem}.joblib'
    val_dir = Path('runs/gradient_boosting_validation')
    if args.final_test:
        out = Path('runs/gradient_boosting') / f'{stem}.npz'
        if out.exists():
            raise FileExistsError(f'{out} exists; do not repeat final test.')
        # Only load checkpoints created locally by this script.
        saved = joblib.load(checkpoint)
        pred = saved['model'].predict(features(d['Xte']))
        y = np.asarray(d['yte']).reshape(-1)
        nan = np.full_like(pred, np.nan)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, y_true=y, mean=pred, lower=nan, upper=nan, subset=args.fd)
        result = dict(config=saved['config'], **metrics(y, pred))
        out.with_suffix('.json').write_text(json.dumps(result, indent=2))
        print(f"{args.fd} FINAL test_rmse {result['rmse']:.2f} | NASA {result['nasa_score']:.2f}")
        return
    X = features(d['Xtr'])
    y = np.asarray(d['ytr']).reshape(-1)
    config = dict(subset=args.fd, seed=args.seed, data_seed=42,
                  max_iter=args.iterations, max_leaf_nodes=args.leaves,
                  learning_rate=args.lr, early_stopping=False,
                  features=['last', 'mean', 'std', 'min', 'max', 'slope'])
    model = HistGradientBoostingRegressor(loss='squared_error',
        max_iter=args.iterations, max_leaf_nodes=args.leaves,
        learning_rate=args.lr, early_stopping=False, random_state=args.seed)
    model.fit(X, y)
    result = metrics(d['yva'], model.predict(features(d['Xva'])))
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(model=model, config=config), checkpoint)
    val_dir.mkdir(parents=True, exist_ok=True)
    (val_dir / f'{stem}_metrics.json').write_text(json.dumps(dict(
        config=config, val_rmse=result['rmse'], val_nasa_score=result['nasa_score']), indent=2))
    print(f"{args.fd} val_rmse {result['rmse']:.2f} | val NASA {result['nasa_score']:.2f}")
    print('Test evaluation deferred. Checkpoint:', checkpoint)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('fd', choices=['FD001', 'FD002', 'FD003', 'FD004'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--iterations', type=int, default=200)
    p.add_argument('--leaves', type=int, default=31)
    p.add_argument('--lr', type=float, default=0.05)
    p.add_argument('--final-test', action='store_true')
    args = p.parse_args()
    if args.iterations < 1 or args.leaves < 2 or args.lr <= 0:
        p.error('iterations >= 1, leaves >= 2 and lr > 0 required')
    run(args)
