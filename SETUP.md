# Setup

Tested on macOS with Python 3.11. Everything runs on a laptop CPU in a few minutes. No GPU or API keys are needed.

1. **Clone the repo**
   ```bash
   git clone https://github.com/josie-barber/ECE386FinalProject.git
   cd ECE386FinalProject
   ```

2. **Create an environment and install the dependencies**
   ```bash
   conda create -n macro python=3.11 -y
   conda activate macro
   pip install -r requirements.txt
   ```
   (Or use `python3 -m venv venv && source venv/bin/activate` instead of conda.)

3. **Download the data and run the main experiment** (~2 min)
   ```bash
   python -m src.run --download
   ```
   This downloads FRED macro data and Yahoo Finance ETF prices into `data/`. Later runs can skip `--download`.

4. **Run the ablation study** (~4 min)
   ```bash
   python -m src.ablation
   ```

5. **Run SHAP and error analysis** (needs step 3 first)
   ```bash
   python -m src.analysis
   ```

All outputs go to `results/`.

**Troubleshooting**
- If a download fails, rerun `python -m src.run --download`. FRED and Yahoo occasionally time out.
- Run the scripts from the terminal with the `macro` environment active, not with VS Code's Run button, which may use a different Python.
