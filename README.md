# Macro-Driven Sector Rotation

Can US macroeconomic data predict which stock market sectors will do best next month?

## Quick Start

```bash
pip install -r requirements.txt
python run.py --download   # first run: pulls FRED macro data + sector ETF prices
python run.py              # later runs use the cached CSVs in data/
```

Results (metrics CSVs and a cumulative-return plot) are written to `results/`.

## How it works

- **Data:** 10 FRED macro series (CPI, payrolls, industrial production, M2, unemployment, fed funds, 10y and 3m yields, consumer sentiment, Baa yield) and monthly prices for the 9 SPDR sector ETFs plus SPY, from Dec 1998 onward.
- **No look-ahead:** macro features are lagged one month (`--pub-lag`) because the data is published after the month ends. Every model is trained only on months before the ones it predicts.
- **Walk-forward evaluation:** the training window expands, with a 10-year minimum, and models are refit every 12 months.
- **Models:** historical mean (baseline), ridge regression, and gradient-boosted trees, with one model per sector.
- **Strategy:** each month, buy the 3 sectors with the highest predicted return. This is compared with equal-weight, 12-month momentum and SPY.

## Layout

```
src/data.py       download + load raw data
src/features.py   stationarity transforms, lagging, target alignment
src/models.py     model definitions
src/backtest.py   walk-forward loop, metrics, strategy
run.py            runs everything
```
