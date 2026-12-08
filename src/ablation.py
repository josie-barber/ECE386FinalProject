# Ablation study: change one design choice at a time and compare out-of-sample
# results over exactly the same months.
#   1. publication lag: 1 month (realistic) vs 0 (assumes macro data is known instantly)
#   2. features: macro only vs macro + sector momentum
#   3. LSTM history window: 12 months vs 1 month (= no sequence memory)
# AI attribution: initial version generated with Claude, reviewed by Josie.

from pathlib import Path

import pandas as pd

from src import backtest, data, features, models
from src.lstm import LSTMRegressor

pd.set_option("display.width", 200)
RESULTS = Path(__file__).resolve().parent.parent / "results"


def evaluate(X, Y, model):
    preds = backtest.walk_forward(X, Y, model)
    base = backtest.walk_forward(X, Y, models.get_models()["hist_mean"])
    m = backtest.prediction_metrics(preds, Y, base)
    s = backtest.strategy_stats(backtest.top_k_strategy(preds, Y))
    return {"oos_r2": m["oos_r2_vs_hist_mean"], "rank_ic": m["rank_ic"], "sharpe": s["sharpe"]}


def main():
    macro, prices = data.load()
    etfs = [e for e in data.SECTOR_ETFS if e in prices.columns]

    def dataset(pub_lag=1, add_momentum=False):
        return features.build_dataset(macro, prices, data.FRED_SERIES, etfs, pub_lag, add_momentum)

    # all configs start on the same month so the test periods are identical
    start = dataset(add_momentum=True)[0].index[0]

    def trimmed(**kw):
        X, Y = dataset(**kw)
        return X.loc[start:], Y.loc[start:]

    all_models = models.get_models()
    rows = []
    for model_name in ["ridge", "gbm", "lstm"]:
        for lag in [1, 0]:
            for mom in [False, True]:
                X, Y = trimmed(pub_lag=lag, add_momentum=mom)
                print(f"{model_name}  lag={lag}  momentum={mom}")
                rows.append({"model": model_name, "pub_lag": lag, "momentum": mom, "lstm_window": 12 if model_name == "lstm" else None,
                             **evaluate(X, Y, all_models[model_name])})

    X, Y = trimmed()
    print("lstm  window=1")
    rows.append({"model": "lstm", "pub_lag": 1, "momentum": False, "lstm_window": 1,
                 **evaluate(X, Y, LSTMRegressor(seq_len=1))})

    table = pd.DataFrame(rows)
    print("\nAblation results (same test months for every row)\n", table.round(3).to_string(index=False))
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "ablation.csv", index=False)


if __name__ == "__main__":
    main()
