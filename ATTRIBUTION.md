# Attribution

## Data sources
- **FRED (Federal Reserve Bank of St. Louis):** CPIAUCSL, PAYEMS, INDPRO, M2SL, UNRATE, FEDFUNDS, GS10, TB3MS, UMCSENT, BAA. https://fred.stlouisfed.org
- **Yahoo Finance via `yfinance`:** monthly adjusted prices for the SPDR sector ETFs and SPY.

## Libraries
pandas, NumPy, scikit-learn, PyTorch, SHAP, matplotlib, yfinance.

## Research
The evaluation design (out-of-sample R² vs. the historical mean, comparing linear, tree and neural models) follows Campbell & Thompson (2008) and Gu, Kelly & Xiu (2020). See the README for references.

## AI tool use

I used Claude (Anthropic) as a coding assistant. Every source file has an attribution comment at the top.

**What was AI-generated:**
- The initial version of all code: `src/data.py`, `src/features.py`, `src/models.py`, `src/lstm.py`, `src/backtest.py`, `run.py`, `ablation.py`, `analysis.py`.
- First drafts of README.md, SETUP.md and this file.

**How I directed the work:**
- I chose the project direction: macro data → sector returns, building on my earlier personal project that pulled OECD macro data and sector ETF returns. That older code was not reused.
- TODO: add your own decisions, e.g. why you chose this over the stock-direction project, which features and benchmarks you asked for, and the order you built things in.

**What I tested, debugged or changed:**
- Ran the full pipeline on the real FRED and Yahoo data and checked the results at each stage.
- Fixed a data issue found while reviewing the first run: Yahoo includes the current, unfinished month, which would put a partial-month return in the last data point. Added code in `download_etfs` to drop it.
- Found that pandas was truncating the result tables and added a display setting in `run.py`.
- A bug in the LSTM came up during the ablation study: with a 1-month window, `Xs[-0:]` returned the whole array instead of nothing, so predictions had the wrong shape. It was fixed by indexing from `len(Xs) - (seq_len - 1)`.
- TODO: add anything else you changed, tuned or rewrote yourself, and what you learned debugging it.
