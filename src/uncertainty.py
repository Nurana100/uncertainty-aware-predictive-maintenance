import numpy as np
import torch

Z90 = 1.645  # a 90% interval is mean +/- 1.645 standard deviations


def gaussian_nll(out, y):
    """out: (batch, 2) = [mean, log_variance]; y: (batch,)."""
    mean, log_var = out[:, 0], out[:, 1]
    return (0.5 * (log_var + (y - mean) ** 2 / torch.exp(log_var))).mean()


def pinball(pred, y, q):
    """Quantile loss for quantile q (0.1, 0.5, 0.9)."""
    diff = y - pred
    return torch.maximum(q * diff, (q - 1) * diff).mean()


def interval(mean, log_var, scale=125.0):
    std = np.exp(0.5 * log_var)
    return mean * scale, (mean - Z90 * std) * scale, (mean + Z90 * std) * scale


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.rand(2000, 1)
    true_std = 0.05 + 0.2 * x[:, 0]                 # noise grows with x
    y = 2 * x[:, 0] + true_std * torch.randn(2000)
    net = torch.nn.Sequential(torch.nn.Linear(1, 32), torch.nn.ReLU(), torch.nn.Linear(32, 2))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for step in range(500):
        opt.zero_grad(); loss = gaussian_nll(net(x), y); loss.backward(); opt.step()
        if step % 100 == 0:
            print(step, round(loss.item(), 3))
    out = net(x).detach()
    learned = torch.exp(0.5 * out[:, 1])
    print("learned std at x~0.1 :", round(learned[x[:, 0] < 0.15].mean().item(), 3), "(true ~0.07)")
    print("learned std at x~0.9 :", round(learned[x[:, 0] > 0.85].mean().item(), 3), "(true ~0.23)")
