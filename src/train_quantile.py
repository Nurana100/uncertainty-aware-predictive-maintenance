import sys, copy, os
import numpy as np
import torch
from data import prepare, RUL_CAP
from train_point import TCN
from uncertainty import pinball

QS = (0.05, 0.5, 0.95)   

def quantile_loss(out, y):
    """out: (batch, 3) = [q10, q50, q90]; 3 pinball itkisinin cəmi."""
    return sum(pinball(out[:, i], y, q) for i, q in enumerate(QS))


def raw_output(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X)).numpy()


def to_cycles(out):
    """Kvantilləri sırala (kəsişməsin deyə) və dövrlərə çevir."""
    out = np.sort(out, axis=1) * RUL_CAP
    return out[:, 1], out[:, 0], out[:, 2]          # mean(=median), lower, upper


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def run(fd, seed=42, epochs=30, batch=256):
    torch.manual_seed(seed); np.random.seed(seed)
    d = prepare(fd)
    model = TCN(d["Xtr"].shape[2], n_out=3)                
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    X, y = torch.from_numpy(d["Xtr"]), torch.from_numpy(d["ytr"] / RUL_CAP)
    yva_t = torch.from_numpy(d["yva"] / RUL_CAP)

    best, best_state = 1e9, None
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = quantile_loss(model(X[idx]), y[idx])
            loss.backward(); opt.step()

        out = raw_output(model, d["Xva"])
        v_loss = quantile_loss(torch.from_numpy(out), yva_t).item()
        v_rmse = rmse(out[:, 1] * RUL_CAP, d["yva"])
        if v_loss < best:
            best, best_state = v_loss, copy.deepcopy(model.state_dict())
        if ep % 5 == 0 or ep == 1:
            print(f"{fd} epoch {ep:2d} val_pinball {v_loss:.4f} val_rmse {v_rmse:.2f}")
    model.load_state_dict(best_state)


    os.makedirs("runs/quantile_tcn", exist_ok=True)

    mean, lower, upper = to_cycles(raw_output(model, d["Xte"]))
    cover = np.mean((d["yte"] >= lower) & (d["yte"] <= upper))
    print(f"{fd} best val_pinball {best:.4f} | test_rmse {rmse(mean, d['yte']):.2f} "
          f"| 90% coverage {cover:.2f} | mean width {np.mean(upper - lower):.1f}")
    np.savez(f"runs/quantile_tcn/{fd}_seed{seed}.npz", y_true=d["yte"], mean=mean,
             lower=lower, upper=upper, subset=fd)

    # Validation: Araz üçün, hər dövr + mühərrik nömrəsi
    mean, lower, upper = to_cycles(raw_output(model, d["Xva"]))
    np.savez(f"runs/quantile_tcn/{fd}_seed{seed}_val.npz", y_true=d["yva"], mean=mean,
             lower=lower, upper=upper, unit=d["uva"], subset=fd)


if __name__ == "__main__":
    fd = sys.argv[1] if len(sys.argv) > 1 else "FD001"
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    run(fd, epochs=epochs)




