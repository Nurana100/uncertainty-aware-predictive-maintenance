import sys, copy, os
import numpy as np
import torch
from data import prepare, RUL_CAP
from train_point import TCN
from uncertainty import gaussian_nll, interval

def raw_output(model, X):
    
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X)).numpy()


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

def run(fd, seed=42, epochs=30, batch=256):
    torch.manual_seed(seed); np.random.seed(seed)
    d = prepare(fd)
    model = TCN(d["Xtr"].shape[2], n_out=2)                 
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
            loss = gaussian_nll(model(X[idx]), y[idx])      
            loss.backward(); opt.step()

        out = raw_output(model, d["Xva"])
        v_nll = gaussian_nll(torch.from_numpy(out), yva_t).item()
        v_rmse = rmse(out[:, 0] * RUL_CAP, d["yva"])
        if v_nll < best:                                   
            best, best_state = v_nll, copy.deepcopy(model.state_dict())
        if ep % 5 == 0 or ep == 1:
            print(f"{fd} epoch {ep:2d} val_nll {v_nll:.3f} val_rmse {v_rmse:.2f}")
    model.load_state_dict(best_state)


    os.makedirs("runs/gaussian_tcn", exist_ok=True)

    out = raw_output(model, d["Xte"])
    mean, lower, upper = interval(out[:, 0], out[:, 1])     # interval() özü 125-ə vurur
    cover = np.mean((d["yte"] >= lower) & (d["yte"] <= upper))
    print(f"{fd} best val_nll {best:.3f} | test_rmse {rmse(mean, d['yte']):.2f} "
          f"| 90% coverage {cover:.2f} | mean width {np.mean(upper - lower):.1f}")
    np.savez(f"runs/gaussian_tcn/{fd}_seed{seed}.npz", y_true=d["yte"], mean=mean,
             lower=lower, upper=upper, std=np.exp(0.5 * out[:, 1]) * RUL_CAP, subset=fd)


    out = raw_output(model, d["Xva"])
    mean, lower, upper = interval(out[:, 0], out[:, 1])
    std = np.exp(0.5 * out[:, 1]) * RUL_CAP
    np.savez(f"runs/gaussian_tcn/{fd}_seed{seed}_val.npz", y_true=d["yva"], mean=mean,
             lower=lower, upper=upper, std=std, unit=d["uva"], subset=fd)


if __name__ == "__main__":
    fd = sys.argv[1] if len(sys.argv) > 1 else "FD001"
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    run(fd, epochs=epochs)