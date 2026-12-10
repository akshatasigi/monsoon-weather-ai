"""Forecast using the saved models. The only place the app/agent get numbers from."""
from functools import lru_cache
import joblib
import pandas as pd
import config as C
from src.data import load
from src.features import build


@lru_cache(maxsize=1)
def _load():
    return joblib.load(C.MODELS / "forecaster.joblib"), build(load())


def forecast(city, date=None):
    """Forecast for `city` made from observations up to `date` (default: last date in data)."""
    match = {c.lower(): c for c in C.CITIES}.get(str(city).strip().lower())
    if not match:
        raise ValueError(f"Unknown city. Choose from: {', '.join(C.CITIES)}")
    bundle, f = _load()
    g = f[f.city == match].dropna(subset=C.VARS)
    if date:
        g = g[g.date <= pd.Timestamp(date)]
    if g.empty:
        raise ValueError("No observations on or before that date")
    row = g.tail(1)
    base = row.date.iloc[0]
    out = {"city": match, "observations_up_to": str(base.date()), "synthetic_demo": bundle["synthetic"], "forecast": []}
    for h in C.HORIZONS:
        day = {"date": str((base + pd.Timedelta(days=h)).date()), "days_ahead": h}
        for t in C.TARGETS:
            m = bundle["models"][(t, h)]
            p = float(m["model"].predict(row[bundle["features"]])[0])
            lo, hi = p - m["q90"], p + m["q90"]
            if t in ("precipitation_sum", "wind_speed_10m_max", "relative_humidity_2m_mean", "cloud_cover_mean"):
                p, lo, hi = max(p, 0), max(lo, 0), max(hi, 0)
            if t in ("relative_humidity_2m_mean", "cloud_cover_mean"):
                p, hi = min(p, 100), min(hi, 100)
            day[t] = {"value": round(p, 1), "range90": [round(lo, 1), round(hi, 1)]}
        out["forecast"].append(day)
    if "heavy" in bundle:
        prob = float(bundle["heavy"]["model"].predict_proba(row[bundle["features"]])[0, 1])
        out["heavy_rain_next_day"] = {"probability": round(prob, 3), "alert": prob >= bundle["heavy"]["threshold"]}
    return out
