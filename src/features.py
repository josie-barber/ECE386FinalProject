# Turn raw macro levels into model features and line them up with
# next-month sector returns, without using information from the future.
# AI attribution: initial version generated with Claude, reviewed by Josie.

import numpy as np
import pandas as pd


def make_stationary(macro, transforms):
    """Apply a per-column transform: 'logdiff' (growth rate), 'diff', or 'level'."""
    out = {}
    for col, how in transforms.items():
        if col not in macro:
            continue
        s = macro[col]
        if how == "logdiff":
            out[col] = np.log(s).diff()
        elif how == "diff":
            out[col] = s.diff()
        else:
            out[col] = s
    return pd.DataFrame(out)


def build_dataset(macro, prices, transforms, etfs, pub_lag=1, add_momentum=False):
    """
    Row t = decision made at the end of month t.
      X[t] = macro data for month t - pub_lag (macro numbers come out with a delay)
             (+ optionally each sector's trailing 1m and 12m return, known at end of month t)
      Y[t] = sector returns during month t + 1
    Returns X, Y (aligned, no NaNs).
    """
    feats = make_stationary(macro, transforms)

    # spreads are informative as levels
    if {"GS10", "TB3MS"} <= set(macro.columns):
        feats["term_spread"] = macro["GS10"] - macro["TB3MS"]
    if {"BAA", "GS10"} <= set(macro.columns):
        feats["credit_spread"] = macro["BAA"] - macro["GS10"]

    feats = feats.shift(pub_lag)

    returns = prices[etfs].pct_change()
    target = returns.shift(-1)

    if add_momentum:
        # price data is known immediately, so no publication lag here
        feats = feats.join(returns.add_suffix("_mom1"), how="outer")
        feats = feats.join(prices[etfs].pct_change(12).add_suffix("_mom12"), how="outer")

    df = feats.join(target, how="inner").dropna()
    return df[feats.columns], df[etfs]
