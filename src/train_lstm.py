"""Point LSTM baseline for C-MAPSS. Train/select on validation; test explicitly."""
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from data import prepare, RUL_CAP


class LSTM(nn.Module):
    def __init__(self, n_in, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.lstm(x)  # (batch, time, hidden)
        return self.head(self.drop(h[:, -1, :]))


def rmse(y, pred):
    return float(np.sqrt(np.mean((np.asarray(y).reshape(-1) - pred) ** 2)))


def nasa_score(y, pred):
    error = pred.astype(np.float64) - np.asarray(y).reshape(-1)
    return float(np.expm1(np.where(error < 0, -error / 13, error / 10)).sum())


@torch.no_grad()
def predict(model, X, device, batch):
    model.eval()
    X = torch.as_tensor(X, dtype=torch.float32)
    return np.concatenate([
        model(x.to(device)).squeeze(-1).cpu().numpy() * RUL_CAP
        for x in X.split(batch)
    ])


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use CPU or a Slurm GPU job.')
    if device.type == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    d = prepare(args.fd)  # Keep the shared data split unchanged (default seed 42).
    model = LSTM(d['Xtr'].shape[2], args.hidden).to(device)
    stem = f'{args.fd}_seed{args.seed}'
    checkpoint = Path('checkpoints/lstm') / f'{stem}.pt'
    val_dir = Path('runs/lstm_validation')
    val_dir.mkdir(parents=True, exist_ok=True)
    config = dict(subset=args.fd, seed=args.seed, epochs=args.epochs,
                  batch=args.batch, hidden=args.hidden, lr=args.lr,
                  device=str(device), data_seed=42, dropout=0.1)

    if args.final_test:
        out = Path('runs/lstm') / f'{stem}.npz'
        if out.exists():
            raise FileExistsError(f'{out} already exists; do not repeat final test.')
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        if saved['config']['hidden'] != args.hidden:
            raise ValueError('Use the same --hidden as the saved checkpoint.')
        model.load_state_dict(saved['state_dict'])
        mean = predict(model, d['Xte'], device, args.batch)
        y = np.asarray(d['yte']).reshape(-1)
        nan = np.full_like(mean, np.nan)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, y_true=y, mean=mean, lower=nan, upper=nan, subset=args.fd)
        metrics = dict(test_rmse=rmse(y, mean), nasa_score=nasa_score(y, mean),
                       config=saved['config'])
        out.with_suffix('.json').write_text(json.dumps(metrics, indent=2))
        print(f"{args.fd} FINAL test_rmse {metrics['test_rmse']:.2f} | NASA {metrics['nasa_score']:.2f}")
        return

    X = torch.as_tensor(d['Xtr'], dtype=torch.float32)
    y = torch.as_tensor(d['ytr'], dtype=torch.float32).reshape(-1) / RUL_CAP
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best, best_epoch, best_state = float('inf'), 0, None
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(X)).split(args.batch):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(X[idx].to(device)).squeeze(-1), y[idx].to(device))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        val_pred = predict(model, d['Xva'], device, args.batch)
        val_rmse = rmse(d['yva'], val_pred)
        history.append(dict(epoch=ep, train_mse=total / len(X), val_rmse=val_rmse))
        if val_rmse < best:
            best, best_epoch = val_rmse, ep
            best_state = copy.deepcopy(model.state_dict())
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(state_dict=best_state, config=config, best_epoch=best_epoch), checkpoint)
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(f'{args.fd} epoch {ep:2d} val_rmse {val_rmse:.2f}', flush=True)
        (val_dir / f'{stem}_metrics.json').write_text(json.dumps(dict(
            config=config, best_epoch=best_epoch, best_val_rmse=best, history=history), indent=2))
    model.load_state_dict(best_state)
    val_nasa = nasa_score(d['yva'], predict(model, d['Xva'], device, args.batch))
    (val_dir / f'{stem}_metrics.json').write_text(json.dumps(dict(
        config=config, best_epoch=best_epoch, best_val_rmse=best,
        val_nasa_score=val_nasa, history=history), indent=2))
    print(f'{args.fd} best val_rmse {best:.2f} | val NASA {val_nasa:.2f} | epoch {best_epoch}')
    print('Test evaluation deferred. Checkpoint:', checkpoint)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fd', choices=['FD001', 'FD002', 'FD003', 'FD004'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--final-test', action='store_true')
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.hidden) < 1 or args.lr <= 0:
        parser.error('epochs, batch, hidden and lr must be positive')
    run(args)
