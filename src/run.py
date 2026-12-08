# Entry point: (optionally) download data, run walk-forward models,
# print metrics, save a cumulative-return plot.
# AI attribution: initial version generated with Claude, reviewed by Josie.

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

pd.set_option("display.width", 200)

from src import backtest, data, features, lstm, models

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="re-download data")
    parser.add_argument("--pub-lag", type=int, default=1)
    args = parser.parse_args()

    if args.download:
        data.download_all()
    macro, prices = data.load()
    etfs = [e for e in data.SECTOR_ETFS if e in prices.columns]

    X, Y = features.build_dataset(macro, prices, data.FRED_SERIES, etfs, args.pub_lag)
    print(f"{len(X)} months, {X.shape[1]} features, {len(etfs)} sectors "
          f"({X.index[0]:%Y-%m} to {X.index[-1]:%Y-%m})")

    RESULTS.mkdir(exist_ok=True)

    # training curve for one LSTM fit on the first 10 years (the first walk-forward window)
    curve_model = models.LSTMRegressor().fit(X.iloc[:120], Y.iloc[:120])
    lstm.plot_curves(curve_model, RESULTS / "lstm_training_curve.png")

    preds = {name: backtest.walk_forward(X, Y, m) for name, m in models.get_models().items()}

    # ensemble: simple average of the three models' predicted returns
    preds["ensemble"] = ((preds["ridge"] + preds["gbm"] + preds["lstm"]) / 3).dropna()

    # prediction quality
    metrics = pd.DataFrame({
        name: backtest.prediction_metrics(p, Y, preds["hist_mean"]) for name, p in preds.items()
    }).T
    print("\nPrediction metrics\n", metrics.round(4))

    # strategies, all evaluated over the same months
    dates = preds["ridge"].index
    strategies = {name: backtest.top_k_strategy(p, Y) for name, p in preds.items() if name != "hist_mean"}
    strategies["equal_weight"] = Y.loc[dates].mean(axis=1)
    momentum = prices[etfs].pct_change(12).reindex(dates)  # trailing 12m return, known at t
    strategies["momentum_top3"] = backtest.top_k_strategy(momentum, Y)
    if data.BENCHMARK in prices:
        strategies["SPY"] = prices[data.BENCHMARK].pct_change().shift(-1).reindex(dates)

    stats = pd.DataFrame({n: backtest.strategy_stats(r) for n, r in strategies.items()}).T
    print("\nStrategy backtest\n", stats.round(3))

    metrics.to_csv(RESULTS / "prediction_metrics.csv")
    for name, p in preds.items():
        p.to_csv(RESULTS / f"preds_{name}.csv")  # used by analysis.py
    stats.to_csv(RESULTS / "strategy_stats.csv")
    ax = pd.DataFrame(strategies).add(1).cumprod().plot(figsize=(9, 5), logy=True)
    ax.set_title("Growth of $1 (walk-forward, out-of-sample)")
    plt.tight_layout()
    plt.savefig(RESULTS / "cumulative_returns.png", dpi=120)


if __name__ == "__main__":
    main()
