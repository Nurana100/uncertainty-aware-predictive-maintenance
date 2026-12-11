"""Combine the Gaussian predictions of several networks (a deep ensemble).

Each of the M members predicts a mean and a std for every window. The ensemble is the equal-weight
MIXTURE of the members, which has
    mean = average of the member means
    var  = average of (std^2 + mean^2)  -  (ensemble mean)^2
so disagreement between the members adds uncertainty.
"""
import numpy as np


def combine_gaussians(means, stds):
    """means, stds: arrays of shape (M, N). Returns (mean, std), each of shape (N,)."""
    means, stds = np.asarray(means, dtype=float), np.asarray(stds, dtype=float)
    mean = means.mean(axis=0)
    var = (stds ** 2 + means ** 2).mean(axis=0) - mean ** 2
    return mean, np.sqrt(np.maximum(var, 1e-12))
