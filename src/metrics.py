import numpy as np


def rmse(true, pred):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def nasa_score(true, pred):
    """NASA asymmetric score: late predictions (pred > true) are penalised more."""
    d = pred - true
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def picp(true, lower, upper):
    """Interval coverage: fraction of true values inside [lower, upper]. Target 0.90 for a 90% interval."""
    return float(np.mean((true >= lower) & (true <= upper)))


def mean_width(lower, upper):
    return float(np.mean(upper - lower))


def pinball(true, pred, q):
    diff = true - pred
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))
