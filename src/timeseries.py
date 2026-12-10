"""Statistical forecasting: ARIMA, SARIMAX, Holt-Winters (needs statsmodels).
Monthly JJAS-aware series per city; the last 24 months are the test set."""
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
import config as C
from src.data import load


def main():
    warnings.filterwarnings("ignore")
    rows = []
    for city, g in load().groupby("city"):
        s = g.set_index("date")["precipitation_sum"].resample("MS").sum()
        tr, te = s[:-24], s[-24:]
        preds = {
            "seasonal_naive": np.tile(tr[-12:].values, 2),
            "arima": ARIMA(tr, order=(2, 0, 2)).fit().forecast(24),
            "sarimax": SARIMAX(tr, order=(1, 0, 1), seasonal_order=(1, 1, 1, 12)).fit(disp=False).forecast(24),
            "holt_winters": ExponentialSmoothing(tr, seasonal="add", seasonal_periods=12).fit().forecast(24),
        }
        for name, p in preds.items():
            e = te.values - np.asarray(p)
            rows.append({"city": city, "model": name, "MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean())})
    out = pd.DataFrame(rows).round(2)
    C.OUT.mkdir(exist_ok=True)
    out.to_csv(C.OUT / "timeseries_monthly.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
