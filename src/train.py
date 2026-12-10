"""Train, compare and select models. Selection uses validation years; test years are only reported.

    python -m src.train          # all models
    python -m src.train --fast   # small set, quick check
"""
import argparse, json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (AdaBoostRegressor, ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, RandomForestRegressor)
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
import config as C
from src.data import load, is_synthetic
from src.features import build, feature_columns


class Subsampled(BaseEstimator, RegressorMixin):
    """Fit a slow model (SVR, Gaussian Process) on a random subset of rows."""
    def __init__(self, model=None, n=3000):
        self.model, self.n = model, n

    def fit(self, X, y):
        idx = np.random.default_rng(0).choice(len(X), min(self.n, len(X)), replace=False)
        self.model_ = clone(self.model).fit(X.iloc[idx], y.iloc[idx])
        return self

    def predict(self, X):
        return self.model_.predict(X)


def model_zoo(fast):
    def scaled(m):
        return make_pipeline(SimpleImputer(), StandardScaler(), m)

    def tree(m):
        return make_pipeline(SimpleImputer(), m)

    zoo = {"ridge": scaled(Ridge(10.0)),
           "hist_gb": HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=200, random_state=0)}
    if fast:
        return zoo
    zoo.update({
        "linear": scaled(LinearRegression()), "lasso": scaled(Lasso(0.01, max_iter=5000)),
        "elastic_net": scaled(ElasticNet(0.01, max_iter=5000)),
        "tree": tree(DecisionTreeRegressor(max_depth=6, random_state=0)),
        "random_forest": tree(RandomForestRegressor(80, min_samples_leaf=5, max_samples=0.5, n_jobs=-1, random_state=0)),
        "extra_trees": tree(ExtraTreesRegressor(80, min_samples_leaf=10, n_jobs=-1, random_state=0)),
        "adaboost": tree(AdaBoostRegressor(n_estimators=50, loss="square", random_state=0)),
        "knn": scaled(KNeighborsRegressor(25)), "svr": Subsampled(scaled(SVR(C=5.0)), 3000),
        "gauss_process": Subsampled(scaled(GaussianProcessRegressor(RBF(8.0) + WhiteKernel(1.0), normalize_y=True,
                                                                    optimizer=None)), 1000),
        "gradient_boosting": tree(GradientBoostingRegressor(n_estimators=100, subsample=0.5, random_state=0)),
        "ann": scaled(MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-2, early_stopping=True, max_iter=300, random_state=0)),
    })
    try:
        from xgboost import XGBRegressor
        zoo["xgboost"] = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.03)
    except ImportError:
        pass
    try:
        from lightgbm import LGBMRegressor
        zoo["lightgbm"] = LGBMRegressor(n_estimators=300, learning_rate=0.03, verbose=-1)
    except ImportError:
        pass
    try:
        from catboost import CatBoostRegressor
        zoo["catboost"] = CatBoostRegressor(iterations=300, depth=5, learning_rate=0.03, verbose=False)
    except ImportError:
        pass
    return zoo


def metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "MSE": mean_squared_error(y, p),
            "RMSE": mean_squared_error(y, p) ** 0.5, "R2": r2_score(y, p)}


def main(fast=False):
    f = build(load())
    cols = feature_columns(f)
    f = f.dropna(subset=[f"{v}_mean14" for v in C.VARS])
    C.OUT.mkdir(exist_ok=True); C.MODELS.mkdir(exist_ok=True)
    rows, bundle = [], {"features": cols, "models": {}, "synthetic": is_synthetic()}

    for target in C.TARGETS:
        for h in C.HORIZONS:
            y = f"y_{target}_h{h}"
            d = f.dropna(subset=[y])
            when = d.date + pd.Timedelta(days=h)       # split on the date being predicted
            tr = d[when <= C.TRAIN_END]
            va = d[(when > C.TRAIN_END) & (when <= C.VAL_END)]
            te = d[when > C.VAL_END]

            # baselines every real model must beat
            clim = tr.groupby(["city", tr.date.dt.dayofyear])[y].mean()
            overall = tr[y].mean()
            for name, part in (("val", va), ("test", te)):
                keys = zip(part.city, part.date.dt.dayofyear)
                for base, pred in (("persistence", part[target].fillna(overall)),
                                   ("climatology", [clim.get(k, overall) for k in keys])):
                    rows.append({"target": target, "horizon": h, "model": base, "split": name, **metrics(part[y], pred)})

            best = None
            for mname, model in model_zoo(fast).items():
                model.fit(tr[cols], tr[y])
                v = metrics(va[y], model.predict(va[cols]))
                rows.append({"target": target, "horizon": h, "model": mname, "split": "val", **v})
                rows.append({"target": target, "horizon": h, "model": mname, "split": "test",
                             **metrics(te[y], model.predict(te[cols]))})
                if best is None or v["RMSE"] < best[0]:
                    best = (v["RMSE"], mname, model)
            _, mname, model = best

            # uncertainty: 90% interval from validation residuals (split-conformal style)
            q = float(np.quantile(np.abs(va[y] - model.predict(va[cols])), 0.9))
            coverage = float((np.abs(te[y] - model.predict(te[cols])) <= q).mean())
            cv = _time_cv(model, tr, cols, y)
            model.fit(tr[cols], tr[y])
            bundle["models"][(target, h)] = {"name": mname, "model": model, "q90": q,
                                             "test_coverage": coverage, "cv_rmse": cv}
            print(f"{target:28s} h={h}  best={mname:13s} interval coverage={coverage:.2f}")

            if target == "precipitation_sum":
                imp = permutation_importance(model, te[cols], te[y], n_repeats=3, random_state=0,
                                             scoring="neg_root_mean_squared_error")
                top = pd.Series(imp.importances_mean, index=cols).nlargest(12)
                top.to_csv(C.OUT / f"importance_rain_h{h}.csv", header=["rmse_increase"])
                top[::-1].plot.barh(figsize=(8, 4), title=f"Rainfall drivers, {h}-day ahead")
                plt.tight_layout(); plt.savefig(C.OUT / f"importance_rain_h{h}.png", dpi=150); plt.close()

    # extreme event: heavy rain tomorrow
    d = f.dropna(subset=["y_precipitation_sum_h1"])
    when = d.date + pd.Timedelta(days=1)
    label = (d["y_precipitation_sum_h1"] >= C.HEAVY_RAIN_MM).astype(int)
    tr, va, te = when <= C.TRAIN_END, (when > C.TRAIN_END) & (when <= C.VAL_END), when > C.VAL_END
    if label[tr].sum() >= 20 and label[va].sum() >= 5:
        clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, max_iter=150, random_state=0)
        clf.fit(d[tr][cols], label[tr])
        pv = clf.predict_proba(d[va][cols])[:, 1]

        def csi(y, yhat):
            hit = ((y == 1) & yhat).sum(); miss = ((y == 1) & ~yhat).sum(); false = ((y == 0) & yhat).sum()
            return float(hit / max(hit + miss + false, 1))

        thr = max(np.linspace(0.02, 0.6, 30), key=lambda t: csi(label[va].values, pv >= t))
        yhat = clf.predict_proba(d[te][cols])[:, 1] >= thr
        res = {"events_in_test": int(label[te].sum()), "threshold": float(thr),
               "precision": float(precision_score(label[te], yhat, zero_division=0)),
               "recall": float(recall_score(label[te], yhat, zero_division=0)),
               "CSI": csi(label[te].values, yhat)}
        bundle["heavy"] = {"model": clf, "threshold": float(thr)}
    else:
        res = {"skipped": "too few heavy-rain days"}
    (C.OUT / "heavy_rain.json").write_text(json.dumps(res, indent=2))

    table = pd.DataFrame(rows).round(3)
    table.to_csv(C.OUT / "metrics.csv", index=False)
    joblib.dump(bundle, C.MODELS / "forecaster.joblib", compress=3)
    write_latex(table, bundle)
    print("heavy rain:", res)
    if is_synthetic():
        print("\n*** SYNTHETIC DATA: these numbers only prove the code runs. ***")


def _time_cv(model, tr, cols, y):
    """3-fold expanding-window cross-validation by calendar date."""
    dates = np.sort(tr.date.unique())
    out = []
    for a, b in TimeSeriesSplit(3).split(dates):
        fit = tr[tr.date.isin(dates[a])]
        # drop rows whose target falls inside the test fold
        fit = fit[fit.date < dates[b[0]] - np.timedelta64(3, "D")]
        ev = tr[tr.date.isin(dates[b])]
        model.fit(fit[cols], fit[y])
        out.append(float(mean_squared_error(ev[y], model.predict(ev[cols])) ** 0.5))
    return float(np.mean(out))


def write_latex(table, bundle):
    """Results table that the paper \\input's, so numbers are never typed by hand."""
    lines = [r"\begin{tabular}{llrrrr}", r"\hline", r"Target & Model (days ahead) & MAE & RMSE & $R^2$ & CV RMSE \\", r"\hline"]
    if bundle["synthetic"]:
        lines.insert(0, r"\textbf{SYNTHETIC DEMO DATA -- NOT RESULTS}\par")
    for (t, h), m in bundle["models"].items():
        r = table[(table.target == t) & (table.horizon == h) & (table.model == m["name"]) & (table.split == "test")].iloc[0]
        row = f"{t} & {m['name']} ({h}) & {r.MAE:.2f} & {r.RMSE:.2f} & {r.R2:.2f} & {m['cv_rmse']:.2f} \\\\"
        lines.append(row.replace("_", r"\_"))
    lines += [r"\hline", r"\end{tabular}"]
    (C.ROOT / "paper" / "results_table.tex").write_text("\n".join(lines))


if __name__ == "__main__":
    from src.train import main, Subsampled  # noqa: F811 - keeps pickled class path importable
    ap = argparse.ArgumentParser(); ap.add_argument("--fast", action="store_true")
    main(ap.parse_args().fast)
