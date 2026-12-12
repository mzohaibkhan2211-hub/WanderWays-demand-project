"""Baselines and a tuned model for WanderWays daily bookings, with time-aware validation.

Forecasting setup: at the forecast origin we know actual bookings up to day t-H and the calendar
(weekday, holidays). We predict bookings for day t, with horizon H = 14 days. Every lag feature is
therefore >= H days old, so no information from the future leaks in.

Run:  python forecasting.py      (writes results/ and figures/)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import ParameterSampler, TimeSeriesSplit
from sklearn.pipeline import Pipeline

H = 14            # forecast horizon in days
TEST_DAYS = 90    # final hold-out, touched once at the very end
CV_SPLITS = 4     # rolling-origin (expanding window) folds on the training part
CV_VAL_DAYS = 60  # length of each validation fold
SEED = 42


# ---------------------------------------------------------------- data / features
def load(path="data/bookings.csv"):
    return pd.read_csv(path, parse_dates=["date"]).sort_values(["package", "date"]).reset_index(drop=True)


def build_features(df, h=H):
    df = df.copy()
    g = df.groupby("package")["bookings"]
    for k in range(4):                                   # same weekday, 1-4 weeks before the origin
        df[f"lag_{h + 7 * k}"] = g.shift(h + 7 * k)
    df["roll7"] = g.transform(lambda s: s.shift(h).rolling(7).mean())
    df["roll28"] = g.transform(lambda s: s.shift(h).rolling(28).mean())
    doy = df["date"].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["package_code"] = df["package"].astype("category").cat.codes
    return df.dropna(subset=[c for c in df.columns if c != "holiday_name"]).reset_index(drop=True)  # first weeks lack history


FEATURES = ["lag_14", "lag_21", "lag_28", "lag_35", "roll7", "roll28", "doy_sin", "doy_cos",
            "dow", "month", "is_weekend", "is_holiday", "package_code"]
CATEGORICAL = ["dow", "package_code"]


# ---------------------------------------------------------------- baselines
def baseline_predictions(d):
    """Only information available at the forecast origin."""
    return {
        "Flat mean (last 28 days)":                 d["roll28"],
        "Seasonal naive (same weekday, 2 wks ago)": d["lag_14"],
        "Weekday average (last 4 same weekdays)":   d[["lag_14", "lag_21", "lag_28", "lag_35"]].mean(axis=1),
    }


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"MAE": np.mean(np.abs(y - p)), "RMSE": np.sqrt(np.mean((y - p) ** 2)),
            "MAPE_%": 100 * np.mean(np.abs((y - p) / y)),
            "WAPE_%": 100 * np.sum(np.abs(y - p)) / np.sum(y)}


# ---------------------------------------------------------------- validation
def date_folds(train_dates):
    """Rolling-origin folds on *dates* (never on rows, so packages stay together and time stays ordered)."""
    tscv = TimeSeriesSplit(n_splits=CV_SPLITS, test_size=CV_VAL_DAYS)
    return [(train_dates[a], train_dates[b]) for a, b in tscv.split(np.arange(len(train_dates)).reshape(-1, 1))]


def make_model(**p):
    """Return the estimator inside a scikit-learn Pipeline, as required by the project criteria."""
    regressor = HistGradientBoostingRegressor(
        loss="poisson",
        categorical_features=[FEATURES.index(c) for c in CATEGORICAL],
        random_state=SEED,
        **p,
    )
    return Pipeline([("regressor", regressor)])


def cv_score(d, train_dates, params):
    scores = []
    for tr_dates, va_dates in date_folds(train_dates):
        tr, va = d[d.date.isin(tr_dates)], d[d.date.isin(va_dates)]
        m = make_model(**params).fit(tr[FEATURES], tr["bookings"])
        scores.append(metrics(va["bookings"], m.predict(va[FEATURES]))["MAE"])
    return np.array(scores)


SEARCH_SPACE = {"learning_rate": [0.02, 0.05, 0.1], "max_iter": [100, 200, 400], "max_depth": [2, 3, 4, 6, None],
                "min_samples_leaf": [10, 20, 40], "l2_regularization": [0, 0.1, 1, 10], "max_leaf_nodes": [8, 15, 31]}


def run(path="data/bookings.csv", out="results", fig_dir="figures", n_iter=25):
    Path(out).mkdir(exist_ok=True); Path(fig_dir).mkdir(exist_ok=True)
    d = build_features(load(path))
    dates = np.sort(d["date"].unique())
    test_dates, train_dates = dates[-TEST_DAYS:], dates[:-TEST_DAYS]
    train, test = d[d.date.isin(train_dates)], d[d.date.isin(test_dates)]

    # 1) baselines on the same CV folds and the same test window
    rows, fold_rows = [], []
    base_all = baseline_predictions(d)
    for name, pred in base_all.items():
        fm = [metrics(d.loc[d.date.isin(va), "bookings"], pred[d.date.isin(va)])["MAE"] for _, va in date_folds(train_dates)]
        t = metrics(test["bookings"], pred[test.index])
        rows.append({"model": name, "cv_MAE_mean": np.mean(fm), "cv_MAE_std": np.std(fm), **{f"test_{k}": v for k, v in t.items()}})
        fold_rows += [{"model": name, "fold": i + 1, "MAE": v} for i, v in enumerate(fm)]

    # 2) default (untuned) model, then tuned model: random search scored on the CV folds only
    default_cv = cv_score(d, train_dates, {})
    search = []
    for p in ParameterSampler(SEARCH_SPACE, n_iter=n_iter, random_state=SEED):
        s = cv_score(d, train_dates, p)
        search.append({**p, "cv_MAE": s.mean()})
    search = pd.DataFrame(search).sort_values("cv_MAE").reset_index(drop=True)
    INT = ("max_iter", "max_depth", "min_samples_leaf", "max_leaf_nodes")
    best = {k: (None if pd.isna(v) else (int(v) if k in INT else float(v))) for k, v in search.iloc[0].drop("cv_MAE").items()}
    tuned_cv = cv_score(d, train_dates, best)

    final = {}
    for name, params, cv in [("HistGradientBoosting (default)", {}, default_cv), ("HistGradientBoosting (tuned)", best, tuned_cv)]:
        m = make_model(**params).fit(train[FEATURES], train["bookings"])   # test touched only here
        pred = pd.Series(m.predict(test[FEATURES]), index=test.index)
        final[name] = pred
        rows.append({"model": name, "cv_MAE_mean": cv.mean(), "cv_MAE_std": cv.std(),
                     **{f"test_{k}": v for k, v in metrics(test["bookings"], pred).items()}})
        fold_rows += [{"model": name, "fold": i + 1, "MAE": v} for i, v in enumerate(cv)]

    res = pd.DataFrame(rows).round(3)
    res.to_csv(f"{out}/metrics.csv", index=False)
    pd.DataFrame(fold_rows).round(3).to_csv(f"{out}/cv_folds.csv", index=False)
    search.round(3).to_csv(f"{out}/tuning_search.csv", index=False)
    json.dump(best, open(f"{out}/best_params.json", "w"), indent=2)

    # Per-package held-out test results for every evaluated model.
    # This includes all three baselines, the default ML model, and the tuned ML model.
    best_base = res[res.model.isin(base_all)].sort_values("cv_MAE_mean").iloc[0]["model"]
    all_test_predictions = {name: pred[test.index] for name, pred in base_all.items()}
    all_test_predictions.update(final)
    pk = []
    for package_name in sorted(test.package.unique()):
        package_mask = test.package == package_name
        y_package = test.loc[package_mask, "bookings"]
        for model_name, predictions in all_test_predictions.items():
            pred_package = np.asarray(predictions)[package_mask.to_numpy()]
            pk.append({"package": package_name, "model": model_name,
                       **metrics(y_package, pred_package)})
    pd.DataFrame(pk).round(3).to_csv(f"{out}/test_by_package.csv", index=False)

    # figures
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    for ax, p in zip(axes, sorted(test.package.unique())):
        mk = test.package == p
        ax.plot(test.loc[mk, "date"], test.loc[mk, "bookings"], color="black", lw=1, label="actual")
        ax.plot(test.loc[mk, "date"], base_all[best_base][test.index][mk], lw=1, label=f"baseline: {best_base}")
        ax.plot(test.loc[mk, "date"], final["HistGradientBoosting (tuned)"][mk], lw=1.4, label="tuned model")
        ax.set_title(p); ax.set_ylabel("bookings")
    axes[0].legend(fontsize=8, loc="upper left"); fig.tight_layout(); fig.savefig(f"{fig_dir}/test_forecast.png", dpi=110); plt.close(fig)

    fr = pd.DataFrame(fold_rows).pivot(index="fold", columns="model", values="MAE")
    fr[[best_base, "HistGradientBoosting (default)", "HistGradientBoosting (tuned)"]].plot(kind="bar", figsize=(9, 4), rot=0, title="Validation MAE per rolling-origin fold")
    plt.ylabel("MAE"); plt.tight_layout(); plt.savefig(f"{fig_dir}/cv_folds.png", dpi=110); plt.close()
    return res, best, best_base, search


if __name__ == "__main__":
    res, best, best_base, search = run()
    print(res.to_string(index=False)); print("\nBest params:", best); print("Best simple baseline (by CV):", best_base)
