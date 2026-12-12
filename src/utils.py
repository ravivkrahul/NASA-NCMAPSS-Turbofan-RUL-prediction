"""Paths, data loading and shared helpers.

Run it once to build the model data from the full dataset:
    python src/utils.py
It reads data/full/*.h5 and writes data/flight_features.csv (one row per flight).
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# All paths are relative to the repo root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
FULL = os.path.join(DATA, "full")
FEATURES = os.path.join(DATA, "flight_features.csv")
FIGURES = os.path.join(ROOT, "outputs", "figures")
TABLES = os.path.join(ROOT, "outputs", "tables")

SEED = 0

# Subset name -> file name in the NASA download. DS08d is left out: its file is truncated.
FILES = {"DS01": "N-CMAPSS_DS01-005.h5", "DS02": "N-CMAPSS_DS02-006.h5", "DS03": "N-CMAPSS_DS03-012.h5",
         "DS04": "N-CMAPSS_DS04.h5", "DS05": "N-CMAPSS_DS05.h5", "DS06": "N-CMAPSS_DS06.h5",
         "DS07": "N-CMAPSS_DS07.h5", "DS08a": "N-CMAPSS_DS08a-009.h5", "DS08c": "N-CMAPSS_DS08c-008.h5"}
# The models use every subset except DS02, as Cohen et al. do
MODELLED = ["DS01", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c"]

CONDITIONS = ["alt", "Mach", "TRA", "T2"]
SENSORS = ["T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50", "Nf", "Nc", "Wf"]
STATS = ["mean", "std", "min", "q1", "median", "q3", "max"]
COMPONENTS = ["fail_Fan", "fail_LPC", "fail_HPC", "fail_HPT", "fail_LPT"]
# Which components eventually fail in each subset (Cohen et al., Table 1): Fan, LPC, HPC, HPT, LPT
FAILS = {"DS01": (0, 0, 0, 1, 0), "DS03": (0, 0, 0, 1, 1), "DS04": (1, 0, 0, 0, 0), "DS05": (0, 0, 1, 0, 0),
         "DS06": (0, 1, 1, 0, 0), "DS07": (0, 0, 0, 0, 1), "DS08a": (1, 1, 1, 1, 1), "DS08c": (1, 1, 1, 1, 1)}
LABELS = ["hs"] + COMPONENTS                                       # predicted together with the RUL
NOT_INPUTS = ["fid", "dataset", "split", "unit", "hs", "RUL"] + COMPONENTS

# Plot colours and style shared by all figures
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#00b894", "#8a8984"
CLASS_COLOURS = {1: BLUE, 2: ORANGE, 3: GREEN}


# ---------- data ----------
def check_full_data():
    """Stop with one line if the full dataset is not in data/full/."""
    missing = [f for f in FILES.values() if not os.path.exists(os.path.join(FULL, f))]
    if missing:
        sys.exit(f"Full N-CMAPSS dataset not found: put the .h5 files in data/full/ "
                 f"(missing {len(missing)} of 9, see README).")


def read_h5(subset, split):
    """One split ('dev' or 'test') of one subset: A, W, X_s, T, Y arrays at 1 Hz."""
    import h5py
    with h5py.File(os.path.join(FULL, FILES[subset]), "r") as f:
        return {k: f[f"{k}_{split}"][()] for k in ["A", "W", "X_s", "T", "Y"]}


def flight_bounds(A):
    """Start and end row of every flight (a new flight starts when unit or cycle changes)."""
    change = np.flatnonzero(np.any(np.diff(A[:, :2], axis=0) != 0, axis=1)) + 1
    return np.r_[0, change], np.r_[change, len(A)]


def load_features():
    """One row per flight of the modelled subsets: labels and the 129 inputs."""
    if not os.path.exists(FEATURES):
        sys.exit("Model data not found: run python src/utils.py first (see README).")
    df = pd.read_csv(FEATURES)
    df["engine"] = df.dataset + "/" + df.split + "/" + df.unit.astype(str)
    return df


def input_columns(df):
    return [c for c in df.columns if c not in NOT_INPUTS + ["engine"]]


def flight_features(W, X, A, Y):
    """Cohen et al.: 7 statistics of the 18 signals per flight, plus duration, flight number and class."""
    df = pd.DataFrame(np.hstack([W, X]).astype(np.float32), columns=CONDITIONS + SENSORS)
    key = [A[:, 0].astype(int), A[:, 1].astype(int)]
    g = df.groupby(key, sort=True)
    parts = {"mean": g.mean(), "std": g.std(), "min": g.min(), "q1": g.quantile(.25),
             "median": g.median(), "q3": g.quantile(.75), "max": g.max()}
    feat = pd.concat({s: parts[s] for s in STATS}, axis=1)
    feat.columns = [f"{c}_{s}" for s, c in feat.columns]
    meta = pd.DataFrame({"unit": key[0], "cycle": key[1], "Fc": A[:, 2].astype(int), "hs": A[:, 3].astype(int),
                         "RUL": Y.ravel()}).groupby(key, sort=True).agg(
        Fc=("Fc", "first"), hs=("hs", "min"), RUL=("RUL", "max"), duration=("unit", "size"))
    out = pd.concat([meta, feat], axis=1).reset_index(names=["unit", "cycle"])
    out["duration"] = out.duration.astype(float)  # seconds at 1 Hz
    return out


def build_model_data():
    """Read the modelled subsets once and write the per-flight statistics."""
    check_full_data()
    parts, fid = [], 0
    for subset in MODELLED:
        for split in ["dev", "test"]:
            d = read_h5(subset, split)
            f = flight_features(d["W"], d["X_s"], d["A"], d["Y"])
            for c, v in zip(COMPONENTS, FAILS[subset]):
                f[c] = v
            f.insert(0, "split", split)
            f.insert(0, "dataset", subset)
            f.insert(0, "fid", np.arange(fid, fid + len(f)))
            fid += len(f)
            parts.append(f)
        print(subset, "done", flush=True)
    pd.concat(parts, ignore_index=True).to_csv(FEATURES, index=False)
    print(f"wrote data/flight_features.csv ({fid} flights)")


# ---------- models ----------
def fit_predict(make_model, df, seed=SEED, inputs=None):
    """Train on a random 80 % of the training flights (as Cohen et al.) and predict the RUL of every test flight.

    The model predicts the health state, the five failure flags (scaled to 0/100) and the RUL together.
    """
    inputs = inputs or input_columns(df)
    train_all = df[df.split == "dev"].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)
    train, _ = train_test_split(train_all, test_size=0.2, random_state=seed)
    scaler = MinMaxScaler().fit(train[inputs])  # each input to 0..1, fitted on training flights only
    targets = np.column_stack([train[LABELS].values * 100, train.RUL.values])
    model = make_model(seed).fit(scaler.transform(train[inputs]), targets)
    return pd.DataFrame({"fid": test.fid, "pred": model.predict(scaler.transform(test[inputs]))[:, -1]})


def test_rmse(df, pred):
    return rmse(pred.pred.values - df.set_index("fid").RUL.loc[pred.fid].values)


def run_model(name, make_model, paper_rmse):
    """Main of each model script: test predictions (seed 0), then a check over four seeds and input sets."""
    df = load_features()
    os.makedirs(TABLES, exist_ok=True)
    pred = fit_predict(make_model, df)
    pred.to_csv(os.path.join(TABLES, f"pred_{name}.csv"), index=False)
    print(f"seed {SEED}: test RMSE {test_rmse(df, pred):.2f}, wrote outputs/tables/pred_{name}.csv")

    # How much does the model rely on the flight number? Four seeds per input set.
    inputs = input_columns(df)
    sets = {"all 129 inputs": inputs, "no flight number": [c for c in inputs if c != "cycle"],
            "flight number + class only": ["cycle", "Fc"]}
    rows = []
    for label, cols in sets.items():
        r = [test_rmse(df, fit_predict(make_model, df, seed, cols)) for seed in range(4)]
        rows.append((label, round(np.mean(r), 2), round(np.std(r, ddof=1), 2)))
        print(f"{label:28s} RMSE {np.mean(r):.2f} +/- {np.std(r, ddof=1):.2f} (4 seeds)")
    print(f"paper (all 129 inputs, 4 seeds): {paper_rmse}")
    pd.DataFrame(rows, columns=["inputs", "rmse_mean", "rmse_sd"]).to_csv(
        os.path.join(TABLES, f"{name}_checks.csv"), index=False)
    print(f"wrote outputs/tables/{name}_checks.csv")


# ---------- metrics ----------
def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def score(e):
    """PHM 2021 challenge score: half RMSE, half exponential penalty (late predictions cost more)."""
    e = np.asarray(e, dtype=float)
    alpha = np.where(e > 0, 1 / 10, 1 / 13)
    return float(0.5 * rmse(e) + 0.5 * np.mean(np.exp(alpha * np.abs(e)) - 1))


def age_only(df):
    """Reference rule without sensors: mean life of training engines of the same class minus flights flown."""
    life = df[(df.split == "dev") & (df.RUL == 0)].groupby("Fc").cycle.mean()
    return (df.Fc.map(life) - df.cycle).clip(lower=0)


# ---------- plots ----------
def plot_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e0",
                         "grid.linewidth": .6, "axes.axisbelow": True, "axes.edgecolor": GREY,
                         "legend.frameon": False, "legend.fontsize": 7.5})
    return plt


def save_figure(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(os.path.join(FIGURES, name + ".png"), dpi=200, bbox_inches="tight")
    print("wrote outputs/figures/" + name + ".png")


if __name__ == "__main__":
    build_model_data()
