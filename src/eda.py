"""Exploratory data analysis on the full N-CMAPSS dataset (needs the .h5 files in data/full/).

    python src/eda.py

Writes outputs/figures/fleet.png, health_params.png, same_flight.png and residuals.png, and prints the
numbers quoted in the report.
"""
import hashlib

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from utils import (CLASS_COLOURS, FILES, GREY, MODELLED, BLUE, ORANGE, SEED, SENSORS, check_full_data,
                   flight_bounds, plot_style, read_h5, save_figure)

HEALTH = ["fan eff.", "fan flow", "LPC eff.", "LPC flow", "HPC eff.", "HPC flow",
          "HPT eff.", "HPT flow", "LPT eff.", "LPT flow"]


def read_all():
    """One row per flight for all nine subsets, the health parameters per flight, data checks, and
    every tenth second of the modelled subsets (for the residuals)."""
    rows, theta, n_rows, n_nan = [], [], 0, 0
    tenth = {"W": [], "X": [], "flight": [], "pos": []}
    for subset in FILES:
        for split in ["dev", "test"]:
            d = read_h5(subset, split)
            n_rows += len(d["A"])
            n_nan += sum(int(np.isnan(d[k]).sum()) for k in ["W", "X_s", "T", "Y"])
            for s, e in zip(*flight_bounds(d["A"])):
                A = d["A"]
                rows.append(dict(dataset=subset, split=split, unit=int(A[s, 0]), cycle=int(A[s, 1]),
                                 Fc=int(A[s, 2]), hs=int(A[s:e, 3].min()), RUL=int(d["Y"][s, 0]),
                                 seconds=int(e - s),
                                 # fingerprint of the altitude, Mach and throttle trace, to find reused flights
                                 trace=hashlib.md5(np.ascontiguousarray(d["W"][s:e, :3])).hexdigest()))
                theta.append(d["T"][s])
                if subset in MODELLED:
                    k = np.arange(s, e, 10)
                    tenth["W"].append(d["W"][k].astype(np.float32)); tenth["X"].append(d["X_s"][k].astype(np.float32))
                    tenth["flight"].append(np.full(len(k), len(rows) - 1))
                    tenth["pos"].append((k - s) / max(e - s - 1, 1))  # position within the flight, 0..1
        print(subset, "read", flush=True)
    fl = pd.DataFrame(rows)
    fl["engine"] = fl.dataset + "/" + fl.split + "/" + fl.unit.astype(str)
    return fl, np.array(theta), n_rows, n_nan, {k: np.concatenate(v) for k, v in tenth.items()}


def print_numbers(fl, n_rows, n_nan):
    e = fl.groupby("engine").agg(Fc=("Fc", "first"), life=("cycle", "size"), healthy=("hs", "sum"))
    e["healthy_h"] = fl[fl.hs == 1].groupby("engine").seconds.sum().reindex(e.index, fill_value=0) / 3600
    print(f"{len(e)} engines, {len(fl)} flights, {n_rows / 1e6:.1f} million rows, {n_nan} missing values")
    print(f"life {e.life.min()}-{e.life.max()} flights, mean {e.life.mean():.0f}; "
          f"{(e.life == 100).sum()} engines stop at exactly 100")
    print("by class: mean life", e.groupby("Fc").life.mean().round(0).to_dict(),
          "| healthy flights", e.groupby("Fc").healthy.mean().round(0).to_dict(),
          "| healthy hours", e.groupby("Fc").healthy_h.mean().round(0).to_dict())
    print(f"healthy flights: {fl.hs.mean():.0%}; distinct flight-condition traces: {fl.trace.nunique()}")
    m = fl[fl.dataset.isin(MODELLED)]
    train, test = m[m.split == "dev"], m[m.split == "test"]
    print(f"modelled data: {train.engine.nunique()} training engines ({len(train)} flights), "
          f"{test.engine.nunique()} test engines ({len(test)} flights); "
          f"test flights whose trace is also in training: {test.trace.isin(train.trace).mean():.1%}")


def fleet_figure(fl):
    plt = plot_style()
    e = fl.groupby("engine").agg(Fc=("Fc", "first"), life=("cycle", "size"), healthy=("hs", "sum"))
    fig, ax = plt.subplots(2, 2, figsize=(6.8, 4.1))
    ax[0, 0].hist([e.life[e.Fc == c] for c in CLASS_COLOURS], np.arange(45, 106, 5), stacked=True,
                  color=list(CLASS_COLOURS.values()), edgecolor="white", linewidth=.8,
                  label=[f"class {c}" for c in CLASS_COLOURS])
    ax[0, 0].set(title="Engine life", xlabel="flights to failure", ylabel="engines")
    ax[0, 0].legend()
    ax[0, 1].hist([fl.seconds[fl.Fc == c] / 3600 for c in CLASS_COLOURS], np.arange(0, 6.01, .25), stacked=True,
                  color=list(CLASS_COLOURS.values()), edgecolor="white", linewidth=.5)
    ax[0, 1].set(title="Flight duration", xlabel="hours", ylabel="flights")
    for c, col in CLASS_COLOURS.items():
        q = e[e.Fc == c]
        ax[1, 0].scatter(q.life, q.healthy, s=16, color=col, edgecolor="white", linewidth=.5)
    ax[1, 0].set(title="Healthy phase against total life", xlabel="flights to failure",
                 ylabel="healthy flights", ylim=(0, None))
    h = fl.groupby("RUL").hs.agg(["sum", "size"])
    ax[1, 1].bar(h.index, h["size"] - h["sum"], width=1, color=GREY, label="degrading")
    ax[1, 1].bar(h.index, h["sum"], bottom=h["size"] - h["sum"], width=1, color="#cfcec8", label="healthy")
    ax[1, 1].set(title="RUL labels", xlabel="RUL (flights)", ylabel="flights")
    ax[1, 1].legend()
    fig.tight_layout()
    save_figure(fig, "fleet")


def health_figure(fl, theta):
    """One health parameter from six subsets, one line per engine, coloured by flight class."""
    plt = plot_style()
    pick = [("DS01", 6), ("DS03", 8), ("DS04", 0), ("DS05", 4), ("DS06", 2), ("DS08c", 1)]
    fig, ax = plt.subplots(2, 3, figsize=(6.8, 3.7))
    for a, (subset, k) in zip(ax.flat, pick):
        for _, g in fl[fl.dataset == subset].groupby("engine"):
            a.plot(g.cycle, 100 * theta[g.index, k], color=CLASS_COLOURS[g.Fc.iloc[0]], lw=1)
        a.set_title(f"{subset}: {HEALTH[k]}")
    for a in ax[1]:
        a.set_xlabel("flight")
    for a in ax[:, 0]:
        a.set_ylabel("modifier (%)")
    fig.legend([plt.Line2D([], [], color=c) for c in CLASS_COLOURS.values()],
               [f"class {c}" for c in CLASS_COLOURS], ncol=3, loc="lower center", bbox_to_anchor=(.5, -.05))
    fig.tight_layout()
    save_figure(fig, "health_params")


def same_flight_figure(fl):
    """The same route flown by DS01 test unit 7 when healthy (flight 7) and at failure (flight 90)."""
    plt = plot_style()
    u = fl[(fl.dataset == "DS01") & (fl.split == "test") & (fl.unit == 7)]
    a_, b_ = u[u.cycle == 7].iloc[0], u[u.cycle == 90].iloc[0]
    assert a_.trace == b_.trace and b_.RUL == 0
    d = read_h5("DS01", "test")
    rows = lambda c: (d["A"][:, 0] == 7) & (d["A"][:, 1] == c)
    ia, ib = rows(7), rows(90)
    t = np.arange(ia.sum()) / 60  # minutes
    fig, ax = plt.subplots(2, 3, figsize=(6.8, 3.7))
    ax[0, 0].plot(t, d["W"][ia, 0] / 1000, color=GREY, lw=1.3)
    ax[0, 0].set(title="Altitude (1000 ft)")
    ax[1, 0].plot(t, d["W"][ia, 2], color=GREY, lw=1.3)
    ax[1, 0].set(title="Throttle TRA (%)")
    for j, (name, k) in enumerate([("T48", 2), ("T50", 3)], 1):
        xa, xb = d["X_s"][ia, k], d["X_s"][ib, k]
        ax[0, j].plot(t, xa, color=BLUE, lw=.8, label="flight 7")
        ax[0, j].plot(t, xb, color=ORANGE, lw=.8, label="flight 90")
        ax[0, j].set(title=f"{name} (°R)")
        ax[1, j].plot(t, xb - xa, color="#3a3a38", lw=.8)
        ax[1, j].set(title=f"{name}: flight 90 − flight 7 (°R)", ylim=(0, None))
        print(f"{name}: range within flight {np.ptp(xa):.0f} deg R, worn engine hotter by {np.mean(xb - xa):.0f} deg R")
    ax[0, 1].legend()
    for a in ax[1]:
        a.set_xlabel("minutes")
    fig.tight_layout()
    save_figure(fig, "same_flight")


def healthy_residuals(fl, d):
    """Following Lovberg's idea: learn each sensor of a healthy engine from the flight condition,
    then keep measured minus expected. The model is gradient-boosted trees, fitted on 400,000 random
    0.1 Hz samples from healthy flights of the training engines."""
    inputs = np.c_[d["W"], fl.Fc.values[d["flight"]], d["pos"]]
    healthy_train = np.flatnonzero((fl.split.eq("dev") & fl.hs.eq(1)).values[d["flight"]])
    fit = np.random.default_rng(SEED).choice(healthy_train, 400000, replace=False)
    healthy_test = (fl.split.eq("test") & fl.hs.eq(1)).values[d["flight"]]
    res = np.empty_like(d["X"])
    r2 = []
    for j in range(len(SENSORS)):
        model = HistGradientBoostingRegressor(max_iter=500, max_leaf_nodes=63, random_state=SEED)
        model.fit(inputs[fit], d["X"][fit, j])
        res[:, j] = d["X"][:, j] - model.predict(inputs)
        r2.append(1 - (res[healthy_test, j] ** 2).mean() / d["X"][healthy_test, j].var())
        print(f"healthy-engine model for {SENSORS[j]}: R2 {r2[-1]:.4f} on healthy test flights", flush=True)
    print(f"lowest R2 over the 14 sensors: {min(r2):.4f}")
    return res


def residual_figure(fl, d, res):
    """Mean T48 per flight before and after removing the flight condition, and the rank correlation
    with RUL inside each test engine for every sensor."""
    plt = plot_style()
    n = np.maximum(np.bincount(d["flight"], minlength=len(fl)), 1)
    mean = lambda A, j: np.bincount(d["flight"], A[:, j], minlength=len(fl)) / n
    raw = {s: mean(d["X"], j) for j, s in enumerate(SENSORS)}
    cor = {s: mean(res, j) for j, s in enumerate(SENSORS)}

    fig, ax = plt.subplots(1, 3, figsize=(6.8, 2.5), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    ds01 = fl[(fl.dataset == "DS01") & (fl.split == "test")]
    for (_, g), m in zip(ds01.groupby("unit"), "os^D"):
        for a, v in zip(ax, [raw, cor]):
            a.plot(g.RUL, v["T48"][g.index], m, ms=2.2, color=CLASS_COLOURS[g.Fc.iloc[0]], alpha=.75, mew=0)
    ax[0].set(title="Mean T48 per flight (°R)", xlabel="RUL (flights)")
    ax[1].set(title="Mean T48 residual (°R)", xlabel="RUL (flights)")
    for a in ax[:2]:
        a.invert_xaxis()

    test = fl[fl.dataset.isin(MODELLED) & (fl.split == "test")]
    rho = {k: [abs(np.mean([spearmanr(v[s][g.index], g.RUL).statistic for _, g in test.groupby("engine")]))
               for s in SENSORS] for k, v in [("raw", raw), ("residual", cor)]}
    o, y = np.argsort(rho["residual"]), np.arange(len(SENSORS))
    r0, r1 = np.array(rho["raw"])[o], np.array(rho["residual"])[o]
    ax[2].hlines(y, r0, r1, color="#cfcec8", lw=1.5, zorder=1)
    ax[2].scatter(r0, y, s=14, color=GREY, label="raw", zorder=2)
    ax[2].scatter(r1, y, s=14, color=BLUE, label="residual", zorder=2)
    ax[2].set_yticks(y, np.array(SENSORS)[o], fontsize=6.5)
    ax[2].set(title="|Spearman ρ| with RUL", xlim=(-.03, 1))
    ax[2].legend(loc="lower right")
    ax[2].grid(axis="y", visible=False)
    classes = sorted(ds01.Fc.unique())
    fig.legend([plt.Line2D([], [], color=CLASS_COLOURS[c], marker="o", ls="") for c in classes],
               [f"class {c}" for c in classes], ncol=3, loc="lower center", bbox_to_anchor=(.33, -.07))
    fig.tight_layout()
    save_figure(fig, "residuals")

    for s in ["T48", "T50", "Wf", "P2", "Nf"]:
        j = SENSORS.index(s)
        print(f"{s}: within-engine |rho| with RUL, raw {rho['raw'][j]:.2f} -> residual {rho['residual'][j]:.2f}")
    last = fl[(fl.dataset == "DS01") & (fl.RUL == 0)]
    print("DS01 last-flight mean T48 residual (deg R):",
          {e.split("/", 1)[1]: round(float(cor["T48"][i]), 1) for e, i in zip(last.engine, last.index)})
    last4 = fl[(fl.dataset == "DS04") & (fl.RUL == 0)]
    print("DS04 engines ending with a lower T48 than healthy:", int((cor["T48"][last4.index] < 0).sum()),
          "of", len(last4))


if __name__ == "__main__":
    check_full_data()
    fl, theta, n_rows, n_nan, tenth = read_all()
    print_numbers(fl, n_rows, n_nan)
    fleet_figure(fl)
    health_figure(fl, theta)
    same_flight_figure(fl)
    residual_figure(fl, tenth, healthy_residuals(fl, tenth))
