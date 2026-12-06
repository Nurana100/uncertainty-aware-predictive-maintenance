import sys, copy, os
import numpy as np
import torch
import torch.nn as nn
from data import prepare, RUL_CAP


class Block(nn.Module):
    def __init__(self, cin, cout, dilation, k=3, p=0.1):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(cin, cout, k, dilation=dilation)
        self.drop = nn.Dropout(p)
        self.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        out = nn.functional.pad(x, (self.pad, 0))
        out = self.drop(torch.relu(self.conv(out)))
        return torch.relu(out + self.res(x))


class TCN(nn.Module):
    def __init__(self, n_in, hidden=64, levels=3, n_out=1):
        super().__init__()
        layers, c = [], n_in
        for i in range(levels):
            layers.append(Block(c, hidden, 2 ** i))
            c = hidden
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x):                    
        h = self.net(x.transpose(1, 2))
        return self.head(h[:, :, -1])


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X)).squeeze(1).numpy() * RUL_CAP


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def run(fd, seed=42, epochs=30, batch=256):
    torch.manual_seed(seed); np.random.seed(seed)
    d = prepare(fd)
    model = TCN(d["Xtr"].shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    X, y = torch.from_numpy(d["Xtr"]), torch.from_numpy(d["ytr"] / RUL_CAP)
    best, best_state = 1e9, None
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(X[idx]).squeeze(1), y[idx])
            loss.backward(); opt.step()
        v = rmse(predict(model, d["Xva"]), d["yva"])
        if v < best:
            best, best_state = v, copy.deepcopy(model.state_dict())
        if ep % 5 == 0 or ep == 1:
            print(f"{fd} epoch {ep:2d} val_rmse {v:.2f}")
    model.load_state_dict(best_state)
    mean = predict(model, d["Xte"])
    print(f"{fd} best val_rmse {best:.2f} | test_rmse {rmse(mean, d['yte']):.2f}")
    os.makedirs("runs/point_tcn", exist_ok=True)
    nan = np.full_like(mean, np.nan)
    np.savez(f"runs/point_tcn/{fd}_seed{seed}.npz", y_true=d["yte"], mean=mean,
             lower=nan, upper=nan, subset=fd)
    mean_v = predict(model, d["Xva"])
    nan_v = np.full_like(mean_v, np.nan)
    np.savez(f"runs/point_tcn/{fd}_seed{seed}_val.npz", y_true=d["yva"], mean=mean_v,
             lower=nan_v, upper=nan_v, unit=d["uva"], subset=fd)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "FD001")
