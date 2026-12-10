"""Download daily weather from the free Open-Meteo archive API (reanalysis based).

    python -m src.data            # real data (needs internet)
    python -m src.data --demo     # SYNTHETIC data, only to test that the code runs
"""
import argparse, time
import numpy as np
import pandas as pd
import requests
import config as C

URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch(city, lat, lon):
    params = {"latitude": lat, "longitude": lon, "start_date": C.START,
              "end_date": C.END, "daily": ",".join(C.VARS), "timezone": "Asia/Kolkata"}
    for attempt in range(4):
        r = requests.get(URL, params=params, timeout=60)
        if r.status_code == 429:            # rate limited
            time.sleep(30 * (attempt + 1))
            continue
        r.raise_for_status()
        df = pd.DataFrame(r.json()["daily"]).rename(columns={"time": "date"})
        df.insert(0, "city", city)
        return df
    raise RuntimeError(f"Open-Meteo rate limit for {city}; try again later")


def synthetic(city, lat, seed):
    rng = np.random.default_rng(seed)
    d = pd.date_range(C.START, C.END)
    doy = d.dayofyear.to_numpy()
    monsoon = np.exp(-((doy - 205) / 45.0) ** 2)
    state = np.zeros(len(d))
    for i in range(1, len(d)):
        state[i] = 0.75 * state[i - 1] + rng.normal(0, 0.6)
    wet = rng.random(len(d)) < np.clip(0.03 + 0.8 * monsoon + 0.1 * state, 0, 1)
    rain = wet * rng.gamma(0.8, 4 + 25 * monsoon * np.exp(0.35 * state))
    tmean = 27 + 4 * np.sin(2 * np.pi * (doy - 60) / 365) - 4 * monsoon + rng.normal(0, 0.8, len(d))
    return pd.DataFrame({
        "city": city, "date": d.strftime("%Y-%m-%d"),
        "precipitation_sum": rain.round(1),
        "temperature_2m_mean": tmean,
        "temperature_2m_max": tmean + 5 - 2 * monsoon + rng.normal(0, 0.8, len(d)),
        "relative_humidity_2m_mean": np.clip(55 + 32 * monsoon + 4 * state + rng.normal(0, 4, len(d)), 10, 100),
        "pressure_msl_mean": 1010 - 6 * monsoon - 0.8 * state + rng.normal(0, 1, len(d)),
        "wind_speed_10m_max": np.clip(12 + 10 * monsoon + 2 * state + rng.normal(0, 2, len(d)), 0, None),
        "cloud_cover_mean": np.clip(20 + 68 * monsoon + 9 * state + rng.normal(0, 10, len(d)), 0, 100),
    })


def load():
    f = C.DATA / "weather.csv"
    if not f.exists():
        raise FileNotFoundError("No data. Run: python -m src.data")
    return pd.read_csv(f, parse_dates=["date"])


def is_synthetic():
    return (C.DATA / "SYNTHETIC").exists()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    C.DATA.mkdir(exist_ok=True)
    frames = []
    for i, (city, (lat, lon)) in enumerate(C.CITIES.items()):
        print("fetching" if not a.demo else "generating SYNTHETIC", city)
        frames.append(synthetic(city, lat, i) if a.demo else fetch(city, lat, lon))
    pd.concat(frames).to_csv(C.DATA / "weather.csv", index=False)
    flag = C.DATA / "SYNTHETIC"
    flag.write_text("synthetic demo data - never report these results") if a.demo else flag.unlink(missing_ok=True)
    print("saved", C.DATA / "weather.csv")
