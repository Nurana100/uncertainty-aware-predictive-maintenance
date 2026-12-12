"""Run the cut-off decision analysis for EVERY model, subset and seed found in runs/ and collect the results.

    python src/run_decision_all.py                 # horizon h = 30
    python src/run_decision_all.py --h 15 30 50   # with the sensitivity check

Needs, for each run, the test file runs/<model>/<FD>_seed<S>.npz AND the validation file
runs/<model>/<FD>_seed<S>_val.npz (thresholds are tuned on validation). Runs without a validation file are listed and skipped.
Writes runs/decision_all.csv (model, subset, seed, ratio, policy, cost, h) and prints the table averaged over seeds.
"""
import argparse
import glob
import os
import re

import pandas as pd

from decision_cutoff import RATIOS, load, sweep


def find_runs(runs_dir):
    found = []
    for path in sorted(glob.glob(os.path.join(runs_dir, "*", "FD*_seed*.npz"))):
        m = re.match(r"(FD\d{3})_seed(\d+)\.npz$", os.path.basename(path))
        if m:
            found.append((os.path.basename(os.path.dirname(path)), m.group(1), int(m.group(2)),
                          path, path[:-4] + "_val.npz"))
    return found


def run_all(runs_dir="runs", hs=(30,), ratios=RATIOS):
    frames, skipped = [], []
    for model, fd, seed, test_path, val_path in find_runs(runs_dir):
        if not os.path.exists(val_path):
            skipped.append(f"{model} {fd} seed {seed}")
            continue
        val, test = load(val_path), load(test_path)
        for h in hs:
            df = sweep(val, test, h=h, ratios=ratios)
            df.insert(0, "seed", seed)
            df.insert(0, "subset", fd)
            df.insert(0, "model", model)
            frames.append(df)
    result = pd.concat(frames, ignore_index=True) if frames else None
    return result, skipped


def summarize(df):
    """Mean and std of the cost over seeds."""
    g = df.groupby(["model", "subset", "h", "ratio", "policy"])["cost"].agg(["mean", "std", "count"]).reset_index()
    return g.rename(columns={"mean": "cost_mean", "std": "cost_std", "count": "seeds"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--h", type=int, nargs="+", default=[30])
    a = ap.parse_args()
    df, skipped = run_all(a.runs_dir, tuple(a.h))
    for s in skipped:
        print("skipped (no validation file):", s)
    if df is None:
        raise SystemExit("No runs with a validation file found.")
    out = os.path.join(a.runs_dir, "decision_all.csv")
    df.to_csv(out, index=False)
    s = summarize(df)
    print(s.pivot_table(index=["model", "subset", "h", "policy"], columns="ratio", values="cost_mean").round(3).to_string())
    print("\nSaved", out)
