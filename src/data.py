import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
OPS = ["op1", "op2", "op3"]
SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11",
           "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
N_CONDITIONS = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}
WINDOW = 30
RUL_CAP = 125
SEED = 42


def load(fd="FD001", root="data/CMAPSS"):
    kw = dict(sep=r"\s+", header=None)
    train = pd.read_csv(f"{root}/train_{fd}.txt", names=COLS, **kw)
    test = pd.read_csv(f"{root}/test_{fd}.txt", names=COLS, **kw)
    rul = pd.read_csv(f"{root}/RUL_{fd}.txt", names=["rul"], header=None)
    return train, test, rul["rul"].values


def add_rul(df):
    df = df.copy()
    life_end = df.groupby("unit")["cycle"].transform("max")
    df["rul"] = (life_end - df["cycle"]).clip(upper=RUL_CAP)
    return df


def split_units(units, val_frac=0.2, seed=SEED):
    """Split by ENGINE, never by row, so no engine appears in both sets."""
    rng = np.random.default_rng(seed)
    units = np.array(sorted(units))
    rng.shuffle(units)
    n_val = int(len(units) * val_frac)
    return units[n_val:], units[:n_val]


class ConditionScaler:
    """Standardise sensors separately inside each operating condition.
    FD002/FD004 have 6 conditions (found by KMeans on the 3 settings);
    FD001/FD003 have 1. Fit on TRAIN engines only."""

    def __init__(self, n_conditions=1, seed=SEED):
        self.n, self.seed = n_conditions, seed

    def _cond(self, df):
        if self.n == 1:
            return np.zeros(len(df), dtype=int)
        return self.km.predict(df[OPS].values)

    def fit(self, df):
        if self.n > 1:
            self.km = KMeans(self.n, n_init=10, random_state=self.seed).fit(df[OPS].values)
        cond = self._cond(df)
        vals = df[SENSORS].values.astype(float)
        self.mean = np.stack([vals[cond == c].mean(0) for c in range(self.n)])
        self.std = np.stack([vals[cond == c].std(0) + 1e-8 for c in range(self.n)])
        return self

    def transform(self, df):
        cond = self._cond(df)
        vals = df[SENSORS].values.astype(float)
        out = df.copy()
        out[SENSORS] = (vals - self.mean[cond]) / self.std[cond]
        return out


def make_windows(df, window=WINDOW):
    """Every full window of `window` cycles; label = RUL at the last cycle.
    Also returns the engine id of each window."""
    X, y, u = [], [], []
    for unit, g in df.groupby("unit"):
        feats = g[SENSORS].values.astype(np.float32)
        rul = g["rul"].values.astype(np.float32)
        for end in range(window, len(g) + 1):
            X.append(feats[end - window:end])
            y.append(rul[end - 1])
            u.append(unit)
    return np.stack(X), np.array(y, dtype=np.float32), np.array(u)


def last_windows(df, true_rul, window=WINDOW):
    """One window per test engine: its final `window` cycles
    (short engines are padded by repeating their first row)."""
    X = []
    for _, g in df.groupby("unit"):
        feats = g[SENSORS].values.astype(np.float32)
        if len(feats) < window:
            pad = np.repeat(feats[:1], window - len(feats), axis=0)
            feats = np.vstack([pad, feats])
        X.append(feats[-window:])
    return np.stack(X), np.asarray(true_rul, dtype=np.float32)


def prepare(fd="FD001", val_frac=0.2, seed=SEED, window=WINDOW, root="data/CMAPSS"):
    """The ONE function the whole team uses to get data."""
    train, test, rul_test = load(fd, root)
    train = add_rul(train)
    tr_units, va_units = split_units(train["unit"].unique(), val_frac, seed)
    tr = train[train["unit"].isin(tr_units)]
    va = train[train["unit"].isin(va_units)]
    scaler = ConditionScaler(N_CONDITIONS[fd], seed).fit(tr)
    tr, va, te = scaler.transform(tr), scaler.transform(va), scaler.transform(test)
    Xtr, ytr, utr = make_windows(tr, window)
    Xva, yva, uva = make_windows(va, window)
    Xte, yte_raw = last_windows(te, rul_test, window)
    return dict(fd=fd, scaler=scaler, tr_units=tr_units, va_units=va_units,
                Xtr=Xtr, ytr=ytr, utr=utr, Xva=Xva, yva=yva, uva=uva,
                Xte=Xte, yte=np.minimum(yte_raw, RUL_CAP), yte_raw=yte_raw)


if __name__ == "__main__":
    print(f"{'subset':7} {'train eng':>9} {'val eng':>8} {'Xtr':>16} {'Xva':>16} {'Xte':>14}")
    for fd in SUBSETS:
        d = prepare(fd)
        print(f"{fd:7} {len(d['tr_units']):9d} {len(d['va_units']):8d} "
              f"{str(d['Xtr'].shape):>16} {str(d['Xva'].shape):>16} {str(d['Xte'].shape):>14}")