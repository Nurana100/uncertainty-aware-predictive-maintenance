"""Create FAKE prediction files so the evaluation code can be tested before real models exist.

    python src/make_fake_runs.py            # writes runs_fake/  (never commit this folder)
"""
import os
import sys

import numpy as np

TEST_ENGINES = {"FD001": 100, "FD002": 259, "FD003": 100, "FD004": 248}


def make(out_dir="runs_fake", seeds=(1, 2, 3)):
    for seed in seeds:
        for fd, n in TEST_ENGINES.items():
            rng = np.random.default_rng(seed * 1000 + int(fd[-1]))
            y = rng.uniform(0, 125, n)

            # fake point model: no interval, larger noise
            mean = y + rng.normal(0, 15, n)
            nan = np.full(n, np.nan)
            os.makedirs(f"{out_dir}/fake_point", exist_ok=True)
            np.savez(f"{out_dir}/fake_point/{fd}_seed{seed}.npz",
                     y_true=y, mean=mean, lower=nan, upper=nan, subset=fd)

            # fake Gaussian model: noise grows with RUL, 90% interval, saves std
            sd = 6 + 0.12 * y
            mean = y + rng.normal(0, sd)
            os.makedirs(f"{out_dir}/fake_gaussian", exist_ok=True)
            np.savez(f"{out_dir}/fake_gaussian/{fd}_seed{seed}.npz",
                     y_true=y, mean=mean, lower=mean - 1.645 * sd, upper=mean + 1.645 * sd,
                     std=sd, subset=fd)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "runs_fake"
    make(out)
    print("Fake runs written to", out)
