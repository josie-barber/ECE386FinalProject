# Attribution

## Data sources
- **FRED (Federal Reserve Bank of St. Louis):** CPIAUCSL, PAYEMS, INDPRO, M2SL, UNRATE, FEDFUNDS, GS10, TB3MS, UMCSENT, BAA. https://fred.stlouisfed.org
- **Yahoo Finance via `yfinance`:** monthly adjusted prices for the SPDR sector ETFs and SPY.

## Libraries
pandas, NumPy, scikit-learn, PyTorch, SHAP, matplotlib, yfinance.

## Research
The evaluation design (out-of-sample R² vs. the historical mean, comparing linear, tree and neural models) follows Campbell & Thompson (2008) and Gu, Kelly & Xiu (2020). See the README for full references.

## AI tool use

**Where this project started.** I began by writing my own prototype pipeline: pulling US macro indicators from the OECD API, downloading monthly sector ETF prices with yfinance, choosing the sector universe and cyclical/defensive split, and normalizing the macro series. The current codebase is a rewrite, but the problem framing, data choices and overall design come from that prototype.

**My role in this project.** I chose the research question and direction, manually reviewed the downloaded macro and price data, ran every stage of the pipeline on the real data, checked the results, and decided which analyses to add next.

**How I used Claude.** I used Claude (Anthropic) to rewrite my prototype as a clean, modular codebase and to extend it. Claude generated the initial version of every file in this repo, and each file says so in a header comment. That covers the FRED data download, walk-forward evaluation, ridge/GBM/LSTM models, ensemble, ablation study, SHAP and error analysis, plus first drafts of the docs.

**What I tested, debugged or changed:**
- Found and fixed the partial-month issue: Yahoo includes the current, unfinished month, which would put a partial-month return in the last data point. I added code in `download_etfs` to drop it.
- Fixed truncated result tables in `run.py` with a pandas display setting.
- An LSTM bug came up during the ablation study: with a 1-month window, `Xs[-0:]` returned the whole array instead of nothing, so predictions had the wrong shape. It was fixed in `src/lstm.py` by indexing from `len(Xs) - (seq_len - 1)`.
- TODO: add anything else you change, tune or rewrite yourself from here on.