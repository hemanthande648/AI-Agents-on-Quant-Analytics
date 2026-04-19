# Quant AI Agent (Portfolio + Insights + API)

This repo scaffolds a **quant/finance AI agent** that can:
- Pull price history (via `yfinance`, or a synthetic fallback)
- Build portfolio strategies (Equal-Weight, Max-Sharpe, HRP)
- Produce *market + trading insights* (regime, trend, volatility) as structured JSON
- Expose everything via a small **FastAPI** server

> Note: This project is for research/education. It does not provide financial advice.

## Quickstart

1) Create a venv and install deps:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2) Run the main script:

```powershell
python quant_agent_level2.py --symbols AAPL MSFT SPY TLT GLD IWM EFA EEM --start 2015-01-01 --end 2024-12-31
```

Outputs:
- `artifacts/quant_dashboard.png`
- `artifacts/quant_level2_summary.csv`

3) Run the API:

```powershell
uvicorn api.main:app --reload
```

Then open:
- `http://127.0.0.1:8000/docs`

## Structure

- `src/quant_agent/` — core library (data, portfolio, metrics, insights)
- `quant_agent_level2.py` — runnable script (Part A portfolio, optional Part B PPO)
- `api/main.py` — FastAPI wrapper around the library

## Optional PPO RL

To run PPO locally, uncomment the RL deps in `requirements.txt` and install them, then run:

```powershell
python quant_agent_level2.py --run-ppo
```
