"""Exploratory data analysis: tables, plots and basic statistical tests."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats
import config as C
from src.data import load, is_synthetic


def main():
    df = load()
    C.OUT.mkdir(exist_ok=True)
    tag = " [SYNTHETIC]" if is_synthetic() else ""
    df.groupby("city")[C.VARS].describe().T.to_csv(C.OUT / "summary_stats.csv")

    monthly = df.groupby(["city", df.date.dt.month])["precipitation_sum"].mean().unstack(0)
    monthly.plot(figsize=(8, 4), marker="o", title="Mean daily rainfall by month" + tag)
    plt.xlabel("Month"); plt.ylabel("mm/day"); plt.tight_layout()
    plt.savefig(C.OUT / "monthly_rainfall.png", dpi=150); plt.close()

    corr = df[C.VARS].corr()
    plt.figure(figsize=(7, 6)); plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1); plt.colorbar()
    plt.xticks(range(len(C.VARS)), C.VARS, rotation=90, fontsize=7)
    plt.yticks(range(len(C.VARS)), C.VARS, fontsize=7)
    plt.title("Correlation" + tag); plt.tight_layout()
    plt.savefig(C.OUT / "correlation.png", dpi=150); plt.close()

    rows = []   # Southwest monsoon (JJAS) total per year + linear trend test
    jjas = df[df.date.dt.month.isin([6, 7, 8, 9])]
    for city, g in jjas.groupby("city"):
        yearly = g.groupby(g.date.dt.year)["precipitation_sum"].sum()
        r = stats.linregress(yearly.index, yearly.values)
        rows.append({"city": city, "mean_JJAS_mm": yearly.mean(), "cv_percent": 100 * yearly.std() / yearly.mean(),
                     "trend_mm_per_year": r.slope, "p_value": r.pvalue})
    pd.DataFrame(rows).round(3).to_csv(C.OUT / "monsoon_trend.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
