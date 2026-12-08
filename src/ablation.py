"""Uncertainty ablation: head type x ensemble size x conformal on/off, from the saved runs only.

    python src/ablation.py

Reads the TEST files in runs/<model>/ (run src/calibrate.py first for the *_conformal models) and writes
    runs/ablation.csv                      one row per model, subset and seed
    report/tables/ablation.tex             RMSE, 90% coverage and mean width (mean over seeds)
    report/tables/conformal.tex            coverage before / after calibration (mean and sd over seeds)
    report/figures/conformal_coverage.png  the same as a figure
"""
import argparse
import os

import numpy as np
import pandas as pd

from calibrate import coverage, find_runs, load, rmse, width

# (model folder, head, ensemble size, conformal)
ROWS = [("gaussian_tcn", "Gaussian", 1, False), ("gaussian_tcn_conformal", "Gaussian", 1, True),
        ("gaussian_ensemble3", "Gaussian", 3, False), ("gaussian_ensemble3_conformal", "Gaussian", 3, True),
        ("gaussian_ensemble", "Gaussian", 5, False), ("gaussian_ensemble_conformal", "Gaussian", 5, True),
        ("quantile_tcn", "Quantile", 1, False), ("quantile_tcn_conformal", "Quantile", 1, True)]
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]


def collect(root="runs"):
    rows = []
    for model, head, size, conf in ROWS:
        for fd, seed, test_path, _ in find_runs(model, root):
            r = load(test_path)
            rows.append(dict(model=model, head=head, size=size, conformal=conf, subset=fd, seed=seed,
                             rmse=rmse(r), coverage=coverage(r), width=width(r)))
    return pd.DataFrame(rows)


def mean_table(df):
    return df.groupby(["model", "subset"])[["rmse", "coverage", "width"]].agg(["mean", "std", "count"])


def ablation_tex(df):
    t = mean_table(df)
    present = [fd for fd in SUBSETS if fd in set(df.subset)]
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Uncertainty ablation on the test sets: RMSE (cycles), coverage of the nominal 90\% "
             r"interval and its mean width (cycles), averaged over seeds (Gaussian and quantile: 5 seeds; "
             r"ensembles: 3 outer seeds). Conformal calibration uses validation half B only.}",
             r"\label{tab:unc_ablation}",
             r"\begin{tabular}{llc" + "ccc" * len(present) + "}", r"\toprule",
             r"Head & Size & Conformal & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{fd}}}" for fd in present)
             + r" \\",
             " & & & " + " & ".join(["RMSE & Cov. & Width"] * len(present)) + r" \\", r"\midrule"]
    for model, head, size, conf in ROWS:
        if model not in set(df.model):
            continue
        cells = []
        for fd in present:
            if (model, fd) in t.index:
                m = t.loc[(model, fd)]
                cells += [f"{m[('rmse', 'mean')]:.2f}", f"{m[('coverage', 'mean')]:.3f}",
                          f"{m[('width', 'mean')]:.1f}"]
            else:
                cells += ["--"] * 3
        lines.append(f"{head} & {size} & {'yes' if conf else 'no'} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def conformal_tex(df):
    t = mean_table(df)
    pairs = [(m, h, s) for m, h, s, c in ROWS if not c and m in set(df.model)
             and f"{m}_conformal" in set(df.model)]
    names = {"gaussian_tcn": "Gaussian TCN", "gaussian_ensemble3": "Ensemble ($M=3$)",
             "gaussian_ensemble": "Ensemble ($M=5$)", "quantile_tcn": "Quantile TCN"}
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Test coverage of the nominal 90\% interval before and after split conformal "
             r"calibration (mean, with the standard deviation over seeds in parentheses).}",
             r"\label{tab:conformal}", r"\begin{tabular}{llcc}", r"\toprule",
             r"Subset & Model & Before & After \\", r"\midrule"]
    for fd in [s for s in SUBSETS if s in set(df.subset)]:
        for i, (m, _, _) in enumerate(pairs):
            cells = []
            for name in (m, f"{m}_conformal"):
                if (name, fd) in t.index:
                    r = t.loc[(name, fd)]
                    sd = r[("coverage", "std")]
                    cells.append(f"{r[('coverage', 'mean')]:.3f}" + ("" if np.isnan(sd) else f" ({sd:.3f})"))
                else:
                    cells.append("--")
            lines.append(f"{fd if i == 0 else ''} & {names[m]} & {cells[0]} & {cells[1]}" + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def plot(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw = [m for m, _, _, c in ROWS if not c and m in set(df.model)]
    labels = {"gaussian_tcn": "Gaussian", "gaussian_ensemble3": "Ens. 3", "gaussian_ensemble": "Ens. 5",
              "quantile_tcn": "Quantile"}
    present = [fd for fd in SUBSETS if fd in set(df.subset)]
    fig, axes = plt.subplots(1, len(present), figsize=(3.0 * len(present), 2.8), sharey=True, squeeze=False)
    for ax, fd in zip(axes[0], present):
        x = np.arange(len(raw))
        for k, (suffix, color, name) in enumerate((("", "#9aa5b1", "before"), ("_conformal", "#2f6fb0", "after"))):
            g = df[(df.subset == fd) & df.model.isin([m + suffix for m in raw])].groupby("model").coverage
            mean, sd = g.mean(), g.std().fillna(0)
            ms = [m + suffix for m in raw]
            ax.bar(x + (k - 0.5) * 0.38, [mean.get(m, np.nan) for m in ms], 0.38,
                   yerr=[sd.get(m, 0) for m in ms], color=color, label=name, capsize=2)
        ax.axhline(0.9, color="black", lw=0.8, ls="--")
        ax.set_title(fd)
        ax.set_xticks(x, [labels[m] for m in raw], rotation=30, fontsize=8)
        ax.set_ylim(0, 1.0)
    axes[0][0].set_ylabel("test coverage (90% nominal)")
    axes[0][0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--report-dir", default="report")
    a = ap.parse_args()
    df = collect(a.runs_dir)
    if df.empty:
        raise SystemExit("no runs found")
    df.to_csv(os.path.join(a.runs_dir, "ablation.csv"), index=False)
    os.makedirs(os.path.join(a.report_dir, "tables"), exist_ok=True)
    os.makedirs(os.path.join(a.report_dir, "figures"), exist_ok=True)
    with open(os.path.join(a.report_dir, "tables", "ablation.tex"), "w") as f:
        f.write(ablation_tex(df))
    with open(os.path.join(a.report_dir, "tables", "conformal.tex"), "w") as f:
        f.write(conformal_tex(df))
    plot(df, os.path.join(a.report_dir, "figures", "conformal_coverage.png"))
    s = df.groupby(["subset", "head", "size", "conformal"])[["rmse", "coverage", "width"]].mean()
    print(s.round(3).to_string())
    print("\nSaved runs/ablation.csv, report/tables/ablation.tex, report/tables/conformal.tex, "
          "report/figures/conformal_coverage.png")
