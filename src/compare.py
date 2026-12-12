"""Compare the age-only rule, Model 1 (random forest) and Model 2 (XGBoost) on the same 2,736 test flights.

    python src/compare.py

Trains both models (seed 0) and writes outputs/tables/comparison.csv and outputs/figures/predictions.png.
It also prints the other numbers quoted in the report.
"""
import os

import numpy as np
import pandas as pd

import model_rf
import model_xgb
from utils import (BLUE, GREY, ORANGE, SEED, TABLES, age_only, fit_predict, load_features, plot_style, rmse,
                   save_figure, score)

MODELS = ["Age only", "Random forest", "XGBoost"]
COLOURS = {"Age only": GREY, "Random forest": ORANGE, "XGBoost": BLUE}


def predictions():
    """Test flights with the true RUL and the prediction of every model."""
    df = load_features()
    t = df[df.split == "test"].reset_index(drop=True)
    t["Age only"] = age_only(df)[df.split == "test"].values
    for name, module in [("Random forest", model_rf), ("XGBoost", model_xgb)]:
        p = fit_predict(module.make_model, df)  # trained on the feature table only
        t[name] = t.fid.map(p.set_index("fid").pred)
    assert len(t) == 2736 and t[MODELS].notna().all().all()
    return t


def table(t):
    """RMSE, MAE and challenge score on all test flights, and split by health state."""
    rows = []
    for group, q in [("all", t.RUL >= 0), ("healthy", t.hs == 1), ("degrading", t.hs == 0)]:
        for m in MODELS:
            e = (t[m] - t.RUL)[q]
            rows.append((group, int(q.sum()), m, rmse(e), float(np.mean(np.abs(e))), score(e)))
    return pd.DataFrame(rows, columns=["flights", "n", "model", "RMSE", "MAE", "score"])


def bootstrap(t, n=5000):
    """95 % range of the RMSE difference between two models, resampling the 36 test engines."""
    idx = np.random.default_rng(SEED).integers(0, 36, (n, 36))
    sq = {m: ((t[m] - t.RUL) ** 2).groupby(t.engine).agg(["sum", "size"]).values for m in MODELS}
    boot = {m: np.sqrt(v[idx, 0].sum(1) / v[idx, 1].sum(1)) for m, v in sq.items()}
    for a, b in [("Age only", "Random forest"), ("Age only", "XGBoost"), ("Random forest", "XGBoost")]:
        lo, hi = np.percentile(boot[a] - boot[b], [2.5, 97.5])
        print(f"  RMSE({a}) - RMSE({b}): 95 % range {lo:.2f} to {hi:.2f}")
    per_engine = {m: v[:, 0] / v[:, 1] for m, v in sq.items()}
    print(f"  XGBoost lower RMSE than random forest on {(per_engine['XGBoost'] < per_engine['Random forest']).sum()}"
          f" of 36 engines; lower than age only on {(per_engine['XGBoost'] < per_engine['Age only']).sum()}")


def details(t):
    print("RMSE by subset:")
    print(pd.DataFrame({m: t.groupby("dataset").apply(lambda g: rmse(g[m] - g.RUL), include_groups=False)
                        for m in MODELS}).round(2).to_string())
    print("mean error (positive = RUL over-estimated):", {m: round(float((t[m] - t.RUL).mean()), 2) for m in MODELS})
    print("correlation of the two models' errors:",
          round(float(np.corrcoef(t["Random forest"] - t.RUL, t.XGBoost - t.RUL)[0, 1]), 2))
    jump = lambda m: t.groupby("engine")[m].apply(lambda p: p.diff().abs().mean()).mean()
    print("average change of the prediction from one flight to the next:",
          {m: round(float(jump(m)), 2) for m in ["Random forest", "XGBoost"]})
    print("bootstrap over engines:")
    bootstrap(t)


def figure(t):
    plt = plot_style()
    fig, ax = plt.subplots(2, 3, figsize=(6.8, 4.3))
    # the test engines with XGBoost's lowest, median and highest RMSE (chosen by rule, not by looks)
    r = t.groupby("engine").apply(lambda g: rmse(g.XGBoost - g.RUL), include_groups=False).sort_values()
    for a, (label, e) in zip(ax[0], [("lowest", r.index[0]), ("median", r.index[18]), ("highest", r.index[-1])]):
        g = t[t.engine == e]
        a.plot(g.cycle, g.RUL, color="#191919", lw=1.1, ls="--", label="true RUL")
        for m in MODELS:
            a.plot(g.cycle, g[m], color=COLOURS[m], lw=1.1 if m == "Age only" else 1.3, label=m)
        a.set(title=f"{label} XGBoost error: {e.replace('/test/', ' unit ')}", xlabel="flight", ylim=(0, 110))
    ax[0, 0].set_ylabel("RUL (flights)")
    for a, m in zip(ax[1], ["Random forest", "XGBoost"]):
        a.scatter(t.RUL, t[m], s=2, color=COLOURS[m], alpha=.35, lw=0)
        a.plot([0, 100], [0, 100], color="#191919", lw=1, ls="--")
        a.set(title=f"{m}, all test flights", xlabel="true RUL", ylabel="predicted RUL", xlim=(0, 100), ylim=(0, 110))
    bins = np.arange(0, 90, 10)
    for m in MODELS:
        err = [rmse((t[m] - t.RUL)[(t.RUL >= b) & (t.RUL < b + 10)]) for b in bins]
        ax[1, 2].plot(bins + 5, err, color=COLOURS[m], lw=1.5, marker="o", ms=3, label=m)
    ax[1, 2].set(title="RMSE by true RUL", xlabel="true RUL", ylim=(0, None))
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, loc="lower center", bbox_to_anchor=(.5, -.045))
    fig.tight_layout()
    save_figure(fig, "predictions")
    print("engines in the top row:", r.index[[0, 18, -1]].tolist())


if __name__ == "__main__":
    t = predictions()
    out = table(t)
    os.makedirs(TABLES, exist_ok=True)
    out.round(2).to_csv(os.path.join(TABLES, "comparison.csv"), index=False)
    print(out.round(2).to_string(index=False))
    print("wrote outputs/tables/comparison.csv")
    details(t)
    figure(t)
