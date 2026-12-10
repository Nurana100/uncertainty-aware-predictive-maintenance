"""Turn prediction files into result tables.

Reads   <runs_dir>/<model>/<FD>_seed<S>.npz
        arrays: y_true, mean, lower, upper, subset   (optional: std)
        point models store NaN in lower/upper.
Writes  <out_dir>/results_per_run.csv
        <out_dir>/results_summary.csv      (mean/std over seeds, per model and subset)
        <out_dir>/results_by_stage.csv     (RMSE and coverage by life stage)
        <out_dir>/coverage_curve.csv       (only for runs that saved `std`)
        <tex_out>                          (LaTeX table for the paper)

Usage:
    python src/evaluate.py
    python src/evaluate.py --runs-dir runs_fake --out-dir runs_fake_out --tex-out runs_fake_out/results.tex
"""
import argparse
import glob
import os
import re
from statistics import NormalDist

import numpy as np
import pandas as pd

# These names must exist in src/metrics.py with the argument order shown:
#   rmse(true, pred)  nasa_score(true, pred)  picp(true, lower, upper)  mean_width(lower, upper)
from metrics import mean_width, nasa_score, picp, rmse

# Life stages by TRUE remaining useful life (test RUL is capped at 125)
STAGES = {"near_failure": (-1, 25), "middle": (25, 75), "early": (75, 1e9)}
NOMINAL_LEVELS = np.round(np.arange(0.50, 0.951, 0.05), 2)


def load_runs(runs_dir):
    runs = []
    for path in sorted(glob.glob(os.path.join(runs_dir, "*", "FD*_seed*.npz"))):
        m = re.match(r"(FD\d{3})_seed(\d+)\.npz$", os.path.basename(path))
        if not m:
            continue
        with np.load(path) as z:
            data = {k: z[k] for k in z.files}
        runs.append(dict(model=os.path.basename(os.path.dirname(path)),
                         subset=m.group(1), seed=int(m.group(2)), z=data))
    return runs


def has_interval(z):
    return bool(np.isfinite(z["lower"]).all() and np.isfinite(z["upper"]).all())


def run_scores(r):
    z, y = r["z"], r["z"]["y_true"]
    row = dict(model=r["model"], subset=r["subset"], seed=r["seed"], n=len(y),
               rmse=rmse(y, z["mean"]), nasa=nasa_score(y, z["mean"]))
    if has_interval(z):
        row["picp"] = picp(y, z["lower"], z["upper"])
        row["width"] = mean_width(z["lower"], z["upper"])
    else:
        row["picp"] = row["width"] = np.nan
    return row


def stage_scores(r):
    z, y = r["z"], r["z"]["y_true"]
    rows = []
    for name, (lo, hi) in STAGES.items():
        m = (y > lo) & (y <= hi)
        row = dict(model=r["model"], subset=r["subset"], seed=r["seed"],
                   stage=name, n=int(m.sum()), rmse=np.nan, picp=np.nan)
        if m.sum() > 0:
            row["rmse"] = rmse(y[m], z["mean"][m])
            if has_interval(z):
                row["picp"] = picp(y[m], z["lower"][m], z["upper"][m])
        rows.append(row)
    return rows


def coverage_rows(r):
    z = r["z"]
    if "std" not in z:
        return []
    rows = []
    for q in NOMINAL_LEVELS:
        k = NormalDist().inv_cdf(0.5 + q / 2)
        lo, hi = z["mean"] - k * z["std"], z["mean"] + k * z["std"]
        rows.append(dict(model=r["model"], subset=r["subset"], seed=r["seed"],
                         nominal=float(q), observed=picp(z["y_true"], lo, hi)))
    return rows


def fmt(mean, std, digits):
    if pd.isna(mean):
        return "--"
    if pd.isna(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} $\\pm$ {std:.{digits}f}"


def write_latex(summary, path):
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Test results per model and C-MAPSS subset (mean $\pm$ std over seeds). "
             r"Coverage is for the nominal 90\% interval.}",
             r"\label{tab:results}",
             r"\begin{tabular}{llcccc}", r"\hline",
             r"Model & Subset & RMSE & NASA score & Coverage & Mean width \\", r"\hline"]
    for _, r in summary.iterrows():
        model = r["model"].replace("_", r"\_")
        cov = "--" if pd.isna(r["picp_mean"]) else f"{r['picp_mean']:.3f}"
        wid = "--" if pd.isna(r["width_mean"]) else f"{r['width_mean']:.1f}"
        lines.append(f"{model} & {r['subset']} & {fmt(r['rmse_mean'], r['rmse_std'], 2)} & "
                     f"{fmt(r['nasa_mean'], r['nasa_std'], 0)} & {cov} & {wid} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table*}"]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main(runs_dir="runs", out_dir="runs", tex_out="report/tables/results.tex"):
    runs = load_runs(runs_dir)
    if not runs:
        print(f"No prediction files found in {runs_dir}/<model>/FD00x_seedN.npz")
        return None
    os.makedirs(out_dir, exist_ok=True)

    per_run = pd.DataFrame([run_scores(r) for r in runs])
    per_run.to_csv(os.path.join(out_dir, "results_per_run.csv"), index=False)

    summary = (per_run.groupby(["model", "subset"])
               .agg(seeds=("seed", "nunique"),
                    rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
                    nasa_mean=("nasa", "mean"), nasa_std=("nasa", "std"),
                    picp_mean=("picp", "mean"), width_mean=("width", "mean"))
               .reset_index())
    summary.to_csv(os.path.join(out_dir, "results_summary.csv"), index=False)

    stage = pd.DataFrame([row for r in runs for row in stage_scores(r)])
    (stage.groupby(["model", "subset", "stage"])
          .agg(n=("n", "mean"), rmse_mean=("rmse", "mean"), picp_mean=("picp", "mean"))
          .reset_index()
          .to_csv(os.path.join(out_dir, "results_by_stage.csv"), index=False))

    cov = [row for r in runs for row in coverage_rows(r)]
    if cov:
        (pd.DataFrame(cov).groupby(["model", "subset", "nominal"])["observed"].mean()
         .reset_index().to_csv(os.path.join(out_dir, "coverage_curve.csv"), index=False))

    write_latex(summary, tex_out)
    print(summary.to_string(index=False))
    print(f"\nWrote tables to {out_dir}/ and {tex_out}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--tex-out", default="report/tables/results.tex")
    a = ap.parse_args()
    main(a.runs_dir, a.out_dir, a.tex_out)
