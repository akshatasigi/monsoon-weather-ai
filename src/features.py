"""Feature engineering. Every feature at day t uses data up to day t only (no leakage)."""
import numpy as np
import pandas as pd
import config as C

LAGS, WINDOWS = [1, 2, 3, 7], [3, 7, 14]


def build(df):
    parts = []
    for city, g in df.groupby("city"):
        g = g.sort_values("date").reset_index(drop=True).copy()
        g[C.VARS] = g[C.VARS].ffill(limit=3)
        new = {}
        for v in C.VARS:
            for lag in LAGS:
                new[f"{v}_lag{lag}"] = g[v].shift(lag)
            for w in WINDOWS:
                new[f"{v}_mean{w}"] = g[v].rolling(w).mean()
        new["pressure_change"] = g["pressure_msl_mean"].diff()
        doy = g["date"].dt.dayofyear
        new["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        new["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        new["lat"], new["lon"] = (pd.Series(x, index=g.index) for x in C.CITIES[city])
        g = pd.concat([g, pd.DataFrame(new)], axis=1)
        for t in C.TARGETS:
            for h in C.HORIZONS:
                g[f"y_{t}_h{h}"] = g[t].shift(-h)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def feature_columns(f):
    return [c for c in f.columns if c not in ("city", "date") and not c.startswith("y_")]
