# Model definitions. Every model is a plain sklearn estimator so the
# walk-forward loop in backtest.py can treat them the same way.
# AI attribution: initial version generated with Claude, reviewed by Josie.

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.lstm import LSTMRegressor


def get_models():
    return {
        # baseline: predict the historical average return of each sector
        "hist_mean": DummyRegressor(strategy="mean"),
        # ridge with the penalty picked by time-ordered CV inside each training window
        "ridge": make_pipeline(
            StandardScaler(),
            RidgeCV(alphas=np.logspace(-1, 4, 30), cv=TimeSeriesSplit(5)),
        ),
        # shallow boosted trees, heavily regularized since data is small and noisy
        "gbm": HistGradientBoostingRegressor(
            max_depth=2, learning_rate=0.03, max_iter=150, l2_regularization=1.0,
            min_samples_leaf=20,
        ),
        # LSTM over the last 12 months of macro data, all sectors at once
        "lstm": LSTMRegressor(),
    }
