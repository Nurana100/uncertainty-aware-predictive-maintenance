import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import load, prepare, SUBSETS, RUL_CAP, N_CONDITIONS

OUT = "report/figures"
os.makedirs(OUT, exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png", dpi=200)
    plt.close(fig)


def lifetimes():
    fig, axes = plt.subplots(1, 4, figsize=(14, 3))
    for ax, fd in zip(axes, SUBSETS):
        train, _, _ = load(fd)
        life = train.groupby("unit")["cycle"].max()
        ax.hist(life, bins=20)
        ax.set_title(f"{fd} (n={len(life)})")
        ax.set_xlabel("engine lifetime (cycles)")
    axes[0].set_ylabel("engines")
    save(fig, "lifetimes")


def sensor_trends(fd="FD001", sensors=("s2", "s7", "s11", "s12"), n_engines=5):
    train, _, _ = load(fd)
    units = sorted(train["unit"].unique())[:n_engines]
    fig, axes = plt.subplots(1, len(sensors), figsize=(14, 3))
    for ax, s in zip(axes, sensors):
        for u in units:
            g = train[train["unit"] == u]
            ax.plot(g["cycle"].max() - g["cycle"], g[s], lw=0.8)
        ax.invert_xaxis()
        ax.set_title(f"{fd} sensor {s}")
        ax.set_xlabel("cycles to failure")
    save(fig, "sensor_trends_fd001")


def rul_cap_example(fd="FD001", unit=1):
    train, _, _ = load(fd)
    g = train[train["unit"] == unit]
    raw = g["cycle"].max() - g["cycle"]
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(g["cycle"], raw, label="true RUL")
    ax.plot(g["cycle"], raw.clip(upper=RUL_CAP), "--", label=f"capped at {RUL_CAP}")
    ax.set_xlabel("cycle")
    ax.set_ylabel("RUL")
    ax.legend()
    save(fig, "rul_cap_example")


def operating_conditions(fd="FD002"):
    d = prepare(fd)
    train, _, _ = load(fd)
    sample = train.sample(6000, random_state=0)
    labels = d["scaler"].km.predict(sample[["op1", "op2", "op3"]].values)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    sc = ax.scatter(sample["op1"], sample["op3"], c=labels, s=4, cmap="tab10")
    ax.set_xlabel("op1")
    ax.set_ylabel("op3")
    ax.set_title(f"{fd}: {N_CONDITIONS[fd]} operating conditions (KMeans)")
    save(fig, "operating_conditions_fd002")


def summary():
    rows = []
    for fd in SUBSETS:
        train, test, _ = load(fd)
        d = prepare(fd)
        life = train.groupby("unit")["cycle"].max()
        rows.append(dict(
            subset=fd, conditions=N_CONDITIONS[fd],
            train_engines=len(life), train_split=len(d["tr_units"]),
            val_split=len(d["va_units"]), test_engines=len(d["Xte"]),
            train_windows=len(d["Xtr"]), val_windows=len(d["Xva"]),
            life_min=int(life.min()), life_mean=round(life.mean(), 1),
            life_max=int(life.max())))
    df = pd.DataFrame(rows)
    df.to_csv("runs/data_summary.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    lifetimes()
    sensor_trends()
    rul_cap_example()
    operating_conditions()
    summary()
    print("figures saved in", OUT)