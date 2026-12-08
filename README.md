# Can Macro Data Predict Sector Returns?

Tests whether US macroeconomic data can predict next-month returns for the 9 S&P sector ETFs, using ridge regression, gradient boosting, an LSTM and an ensemble, evaluated with a walk-forward backtest from 2009 to 2026.

## What it Does

This project asks one question: **can publicly available US macroeconomic data (inflation, jobs, interest rates, credit spreads, consumer sentiment) predict which stock market sectors will do best next month?** It builds a dataset of 10 FRED macro series and the 9 SPDR sector ETFs from 1998 to 2026. It then trains ridge regression, gradient-boosted trees, an LSTM and an ensemble to forecast next-month sector returns, using a walk-forward setup that never sees the future. Finally, it tests a "buy the top 3 predicted sectors" strategy against real-world benchmarks. The best model, gradient-boosted trees, kept pace with the S&P 500 (14.4% vs. 14.5% a year from 2009 to 2026) using only public economic data, which roughly 9 in 10 professional large-cap funds fail to do over 15 years. Ablations, SHAP and error analysis show which economic signals drive the models, why more complex models struggle, and why their skill appears strongest during market crises.

## Quick Start

```bash
conda create -n macro python=3.11 -y && conda activate macro
pip install -r requirements.txt
python -m src.run --download   # download data, train all models, backtest
python -m src.ablation         # design-choice comparisons (~4 min)
python -m src.analysis         # SHAP + error analysis (run after src.run)
```

All tables and figures are saved to `results/`. See [SETUP.md](SETUP.md) for details.

## Video Links

- [Demo video](videos/demo.mp4)
- [Technical walkthrough](videos/CodeWalkthrough.mp4)

## Evaluation

Out-of-sample period: Dec 2008 to Oct 2026.

**Prediction quality** (OOS R² is relative to the historical mean; rank IC is the average monthly Spearman correlation between predicted and actual sector rankings)

| Model | RMSE | OOS R² | Hit rate | Rank IC |
|---|---|---|---|---|
| Historical mean | 0.0547 | 0.000 | 0.607 | −0.040 |
| Ridge | 0.0551 | −0.014 | 0.592 | −0.041 |
| Gradient boosting | 0.0566 | −0.070 | 0.546 | −0.009 |
| LSTM | 0.0558 | −0.041 | 0.548 | −0.023 |
| Ensemble | 0.0552 | −0.019 | 0.559 | −0.023 |

**Strategy backtest**

| Strategy | Annual return | Volatility | Sharpe | Max drawdown |
|---|---|---|---|---|
| Ridge top 3 | 9.8% | 16.7% | 0.64 | −26.0% |
| GBM top 3 | 14.4% | 16.1% | 0.92 | −22.9% |
| LSTM top 3 | 12.4% | 15.7% | 0.83 | −20.2% |
| Ensemble top 3 | 12.2% | 15.7% | 0.82 | −24.9% |
| Equal weight | 13.5% | 14.6% | 0.94 | −23.6% |
| Momentum top 3 | 13.7% | 14.3% | 0.97 | −19.9% |
| SPY | 14.5% | 14.9% | 0.99 | −23.9% |

![Growth of $1 for each strategy, 2009–2026 (log scale)](results/cumulative_returns.png)

**Findings**

- **No model beats the historical mean at predicting returns.** Every model's OOS R² is negative, which matches Welch & Goyal's result for the overall market. More flexible models (GBM, LSTM) overfit more.
- **The ensemble improves accuracy but not the strategy.** Averaging lowers error compared with GBM and the LSTM, but it blurs the sector rankings, so its Sharpe ratio is lower than GBM's.
- **Ablation (`results/ablation.csv`, identical test months):**
  - Removing the publication lag, which lets the model see data it couldn't have had in real time, did not help and made GBM and the LSTM worse. Monthly macro data is mostly priced in before it's released.
  - Adding sector momentum features helped ridge slightly (Sharpe 0.57 → 0.68) but hurt GBM and the LSTM. More features plus little data means more overfitting.
  - The LSTM's 12-month window beat a 1-month window (Sharpe 0.89 vs 0.79), so sequence history adds a little.
- **Interpretability (`results/shap_gbm_heatmap.png`, `results/ridge_coefficients.png`).** The features GBM relies on most are the Baa corporate yield (credit risk), industrial production, CPI, the fed funds rate and the term spread. These are economically sensible drivers, even though they don't translate into reliable forecasts.
- **Error analysis (`results/rolling_rank_ic.png`, `results/errors_by_*.csv`, `results/worst_months.csv`).**
  - Errors roughly double in stress periods (late 2008–09, COVID, the 2022 rate hikes). The worst months are March–April 2020 and early 2009, which were sudden shocks and rebounds that macro data can't anticipate.
  - In those same 19 stress months, the nonlinear models ranked sectors well (rank IC +0.15 to +0.24) while ridge did not. That's a small sample, but it suggests macro data matters most for relative sector performance in crises.
  - Energy is the hardest sector to predict and consumer staples is the easiest. Each sector's error closely tracks its volatility.

## Motivation and Related Work

Return predictability from macro variables is a long-running question in finance. Welch & Goyal (2008) showed that most macro predictors of the overall market fail out of sample. Gu, Kelly & Xiu (2020) found that machine learning models, especially neural networks and trees, can find small but real predictability in individual stock returns. This project takes their approach (compare linear, tree and neural models out of sample against a historical-mean benchmark, using the out-of-sample R² from Campbell & Thompson, 2008) and applies it at the sector level, using only macro data.

## Approach

**Data (`src/data.py`).** 10 monthly FRED series plus the term spread (10y − 3m) and credit spread (Baa − 10y) as derived features. Monthly prices come from Yahoo Finance for XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY and SPY, covering Dec 1998 to Oct 2026 (333 months).

**Avoiding look-ahead bias (`src/features.py`).** Macro data is published weeks after the month ends, so features for month *t* use macro data from month *t − 1*. Growth series (CPI, payrolls, industrial production, M2) become log changes, and rates become first differences. The current, unfinished month is dropped.

**Walk-forward evaluation (`src/backtest.py`).** Models train on an expanding window, with at least 10 years of data, and are refit every 12 months. They always predict months they have never seen. Scaling and hyperparameter selection (RidgeCV with time-ordered CV, LSTM early stopping) happen inside each training window.

**Models (`src/models.py`, `src/lstm.py`).**
| Model | Why |
|---|---|
| Historical mean | Standard baseline in the return-prediction literature |
| Ridge | Linear and heavily regularized, so the natural first model with this little data |
| Gradient boosting | Captures nonlinear effects and interactions between macro variables |
| LSTM | Reads the last 12 months of macro data as a sequence and predicts all 9 sectors at once |
| Ensemble | Average of ridge, GBM and LSTM, to reduce variance |

The LSTM uses dropout, LayerNorm, AdamW weight decay, gradient clipping, ReduceLROnPlateau and early stopping on a time-ordered validation split, because roughly 100–300 training sequences is very little for a neural network.

**Strategy.** Each month, hold the 3 sectors with the highest predicted return, equally weighted. The benchmarks are equal-weight across all 9 sectors, a 12-month momentum top-3 rule, and SPY.

## Code Layout

```
src/                 all source code
  data.py            download + load FRED and Yahoo Finance data
  features.py        stationarity transforms, publication lag, target alignment
  models.py          model definitions (baseline, ridge, GBM, LSTM)
  lstm.py            PyTorch LSTM wrapped as an sklearn-style estimator
  backtest.py        walk-forward loop, metrics, top-k strategy
  run.py             main experiment
  ablation.py        ablation study
  analysis.py        SHAP + error analysis
data/                downloaded data (created by src.run --download)
models/              notes on model definitions (models are retrained each window, no saved weights)
notebooks/           not used (all analysis is in scripts)
results/             output tables and figures
videos/              demo and technical walkthrough videos
docs/                additional documentation
```

## References

- Campbell, J. Y., & Thompson, S. B. (2008). Predicting excess stock returns out of sample: Can anything beat the historical average? *Review of Financial Studies*, 21(4).
- Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5).
- S&P Dow Jones Indices. SPIVA U.S. Scorecard, year-end 2024.
- Welch, I., & Goyal, A. (2008). A comprehensive look at the empirical performance of equity premium prediction. *Review of Financial Studies*, 21(4).
