"""Plot expected cost against the cost ratio C_f / C_s for every policy.

    python src/plot_decision.py --demo
    python src/plot_decision.py --csv runs/decision_gaussian_tcn_FD001_seed42.csv --out report/figures/decision_cost.png
Several --csv files are averaged (for example one per seed).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402
import pandas as pd  # noqa: E402

from decision_cutoff import demo_data, sweep  # noqa: E402

STYLE = {"oracle": ("k", "--"), "never_service": ("gray", ":"), "always_service": ("gray", "-."),
         "point_threshold": ("tab:blue", "-"), "lower_quantile_threshold": ("tab:orange", "-"),
         "probability_rule": ("tab:green", "-")}


def plot(df, out, title=""):
    # "never service" grows far beyond the other lines and would squash them, so it is left out
    # (mention it in the caption). Re-add it by removing the next line.
    df = df[df["policy"] != "never_service"]
    df = df.groupby(["policy", "ratio"], as_index=False)["cost"].mean()
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for policy, g in df.groupby("policy"):
        color, ls = STYLE.get(policy, (None, "-"))
        ax.plot(g["ratio"], g["cost"], color=color, ls=ls, marker="o", ms=3, label=policy.replace("_", " "))
    ax.set_xscale("log")
    ax.set_xticks(sorted(df["ratio"].unique()))
    ax.set_xticklabels([str(int(r)) for r in sorted(df["ratio"].unique())])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0, 1.45 * df["cost"].max())
    ax.set_xlabel("cost ratio $C_f / C_s$")
    ax.set_ylabel("expected cost per engine (units of $C_s$)")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, ncol=2, loc="upper center")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--csv", nargs="*", default=[])
    ap.add_argument("--out", default="report/figures/decision_cost.png")
    ap.add_argument("--model", help="for decision_all.csv: plot only this model, e.g. gaussian_tcn")
    ap.add_argument("--subset", help="for decision_all.csv: plot only this subset, e.g. FD001")
    ap.add_argument("--h", type=int, help="for decision_all.csv: plot only this horizon")
    a = ap.parse_args()
    if a.demo:
        val, test = demo_data(n_val=20000, n_test=40000, seed=1)
        df, title = sweep(val, test, h=30), "DEMO (fake predictions)"
        a.out = a.out.replace("decision_cost", "decision_cost_DEMO")
    else:
        df = pd.concat([pd.read_csv(p) for p in a.csv])
        for col, val in (("model", a.model), ("subset", a.subset), ("h", a.h)):
            if val is not None and col in df:
                df = df[df[col] == val]
        # never average different models / subsets / horizons into one line without saying so
        for col in ("model", "subset", "h"):
            if col in df and df[col].nunique() > 1:
                raise SystemExit(f"The data contain several values of '{col}': {sorted(df[col].unique())}. "
                                 f"Choose one with --{col}.")
        title = ", ".join(str(df[c].iloc[0]) for c in ("model", "subset") if c in df and len(df))
        if "h" in df and len(df):
            title += f" (h = {df['h'].iloc[0]})"
    plot(df, a.out, title)
    print("Saved", a.out)
