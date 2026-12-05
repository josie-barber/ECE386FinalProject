# Walk-forward evaluation: train only on the past, predict the next block of
# months, roll forward. Then score predictions and run a simple sector-rotation
# strategy on them.
# AI attribution: initial version generated with Claude, reviewed by Josie.

import numpy as np
import pandas as pd
from sklearn.base import clone


def walk_forward(X, Y, model, min_train=120, refit_every=12):
    """Expanding-window predictions, refit every `refit_every` months.
    One model per sector, unless the model predicts all sectors at once (multi_output)."""
    preds = pd.DataFrame(np.nan, index=Y.index, columns=Y.columns)
    for start in range(min_train, len(X), refit_every):
        train, test = X.index[:start], X.index[start:start + refit_every]
        if getattr(model, "multi_output", False):
            m = clone(model).fit(X.loc[train], Y.loc[train])
            preds.loc[test] = m.predict(X.loc[test])
            continue
        for etf in Y.columns:
            m = clone(model).fit(X.loc[train], Y.loc[train, etf])
            preds.loc[test, etf] = m.predict(X.loc[test])
    return preds.dropna()


def prediction_metrics(preds, Y, baseline_preds):
    y = Y.loc[preds.index]
    base = baseline_preds.loc[preds.index]
    err = ((y - preds) ** 2).values.sum()
    base_err = ((y - base) ** 2).values.sum()
    rank_ic = preds.rank(axis=1).corrwith(y.rank(axis=1), axis=1)
    return {
        "rmse": np.sqrt(((y - preds) ** 2).values.mean()),
        "oos_r2_vs_hist_mean": 1 - err / base_err,
        "hit_rate": (np.sign(preds) == np.sign(y)).values.mean(),
        "rank_ic": rank_ic.mean(),
    }


def top_k_strategy(scores, Y, k=3):
    """Each month, hold the k highest-scoring sectors equally weighted."""
    y = Y.loc[scores.index]
    picks = scores.rank(axis=1, ascending=False) <= k
    return (y * picks).sum(axis=1) / k


def strategy_stats(r):
    cum = (1 + r).cumprod()
    return {
        "ann_return": cum.iloc[-1] ** (12 / len(r)) - 1,
        "ann_vol": r.std() * np.sqrt(12),
        "sharpe": r.mean() / r.std() * np.sqrt(12),
        "max_drawdown": (cum / cum.cummax() - 1).min(),
    }
