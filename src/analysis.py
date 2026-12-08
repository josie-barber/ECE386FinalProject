# Interpretability + error analysis. Run after src/run.py (it reads the saved predictions).
#   1. SHAP values for gradient boosting and standardized ridge coefficients:
#      which macro variables drive each sector's prediction?
#   2. Error analysis: how prediction quality changes over time, in stress periods
#      vs normal months, by sector, and the worst-predicted months.
# AI attribution: initial version generated with Claude, reviewed by Josie.

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone

from src import data, features, models

pd.set_option("display.width", 200)
RESULTS = Path(__file__).resolve().parent.parent / "results"

# market stress periods inside the test window (GFC tail, COVID crash, 2022 rate-hike selloff)
STRESS = [("2008-12-01", "2009-06-01"), ("2020-02-01", "2020-04-01"), ("2022-01-01", "2022-10-01")]


def heatmap(df, title, path, cmap="viridis", center=False):
    plt.figure(figsize=(10, 4.5))
    lim = np.abs(df.values).max()
    kw = {"vmin": -lim, "vmax": lim} if center else {}
    plt.imshow(df.values, aspect="auto", cmap=cmap, **kw)
    plt.colorbar()
    plt.xticks(range(df.shape[1]), df.columns, rotation=45, ha="right")
    plt.yticks(range(df.shape[0]), df.index)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def interpretability(X, Y):
    """Fit on all data (for explanation only, not evaluation)."""
    all_models = models.get_models()
    shap_imp, ridge_coef = {}, {}
    for etf in Y.columns:
        gbm = clone(all_models["gbm"]).fit(X, Y[etf])
        sv = shap.TreeExplainer(gbm).shap_values(X)
        shap_imp[etf] = np.abs(sv).mean(axis=0)

        ridge = clone(all_models["ridge"]).fit(X, Y[etf])
        ridge_coef[etf] = ridge[-1].coef_  # per 1 std dev move in each feature

    shap_imp = pd.DataFrame(shap_imp, index=X.columns).T
    ridge_coef = pd.DataFrame(ridge_coef, index=X.columns).T

    heatmap(shap_imp, "Gradient boosting: mean |SHAP| by sector and feature",
            RESULTS / "shap_gbm_heatmap.png")
    heatmap(ridge_coef, "Ridge: standardized coefficients by sector and feature",
            RESULTS / "ridge_coefficients.png", cmap="RdBu", center=True)

    print("\nTop 5 features by mean |SHAP| (gradient boosting, all sectors)\n",
          shap_imp.mean().sort_values(ascending=False).head(5).round(5))
    shap_imp.to_csv(RESULTS / "shap_gbm.csv")
    ridge_coef.to_csv(RESULTS / "ridge_coefficients.csv")


def month_stats(p, y):
    """Per-month cross-sectional rank IC and squared error."""
    ic = p.rank(axis=1).corrwith(y.rank(axis=1), axis=1)
    se = ((p - y) ** 2).mean(axis=1)
    return ic, se


def error_analysis(preds, Y):
    # relabel each row by the month whose return is being predicted (row t predicts month t+1),
    # so dates here line up with real market events
    to_return_month = lambda df: df.set_axis(df.index + pd.offsets.MonthBegin(1))
    preds = {n: to_return_month(p) for n, p in preds.items()}
    Y = to_return_month(Y)
    names = [n for n in preds if n != "hist_mean"]

    # 1. rolling 12-month rank IC over time, with stress periods shaded
    plt.figure(figsize=(10, 4.5))
    for n in names:
        ic, _ = month_stats(preds[n], Y.loc[preds[n].index])
        plt.plot(ic.rolling(12).mean(), label=n)
    for a, b in STRESS:
        plt.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="red", alpha=0.15)
    plt.axhline(0, color="black", lw=0.8)
    plt.title("Rolling 12-month rank IC (red = stress periods)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "rolling_rank_ic.png", dpi=120)
    plt.close()

    # 2. stress vs normal months, and down vs up markets
    rows = []
    for n in names:
        p = preds[n]
        y = Y.loc[p.index]
        ic, se = month_stats(p, y)
        stress = pd.Series(False, index=p.index)
        for a, b in STRESS:
            stress |= (p.index >= a) & (p.index <= b)
        down = y.mean(axis=1) < 0
        for label, mask in [("normal", ~stress), ("stress", stress), ("up market", ~down), ("down market", down)]:
            rows.append({"model": n, "regime": label, "months": int(mask.sum()),
                         "rank_ic": ic[mask].mean(), "rmse": np.sqrt(se[mask].mean())})
    regimes = pd.DataFrame(rows)
    print("\nPrediction quality by regime\n", regimes.round(4).to_string(index=False))

    # 3. per-sector errors for the ensemble
    p = preds["ensemble"]
    y = Y.loc[p.index]
    sectors = pd.DataFrame({
        "rmse": np.sqrt(((p - y) ** 2).mean()),
        "hit_rate": (np.sign(p) == np.sign(y)).mean(),
        "return_vol": y.std(),
    }).sort_values("rmse", ascending=False)
    print("\nEnsemble errors by sector (hardest first)\n", sectors.round(4))

    # 4. worst-predicted months for the ensemble
    _, se = month_stats(p, y)
    worst = pd.DataFrame({"rmse": np.sqrt(se), "avg_sector_return": y.mean(axis=1)})
    worst = worst.sort_values("rmse", ascending=False).head(10)
    worst.index.name = "return_month"
    print("\nEnsemble's 10 worst months\n", worst.round(4))

    regimes.to_csv(RESULTS / "errors_by_regime.csv", index=False)
    sectors.to_csv(RESULTS / "errors_by_sector.csv")
    worst.to_csv(RESULTS / "worst_months.csv")


def main():
    macro, prices = data.load()
    etfs = [e for e in data.SECTOR_ETFS if e in prices.columns]
    X, Y = features.build_dataset(macro, prices, data.FRED_SERIES, etfs)
    preds = {f.stem.removeprefix("preds_"): pd.read_csv(f, index_col=0, parse_dates=True)
             for f in RESULTS.glob("preds_*.csv")}

    interpretability(X, Y)
    error_analysis(preds, Y)


if __name__ == "__main__":
    main()
