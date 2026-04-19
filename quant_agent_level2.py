from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from quant_agent.config import BacktestConfig, DataConfig
from quant_agent.data_sources import load_prices, prices_to_returns
from quant_agent.metrics import summary_table
from quant_agent.plots import plot_dashboard
from quant_agent.portfolio import backtest_rebalanced, buy_and_hold, equal_weight, hrp, max_sharpe


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Quant Agent Level 2 (Portfolio + optional PPO)")
    p.add_argument("--symbols", nargs="+", default=["AAPL", "MSFT", "SPY", "TLT", "GLD", "IWM", "EFA", "EEM"])
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default="2024-12-31")
    p.add_argument("--rebalance", default="M", choices=["D", "W", "M"])
    p.add_argument("--trading-cost-bps", type=float, default=0.0)
    p.add_argument("--risk-free", type=float, default=0.0)

    p.add_argument("--portfolio-weights-csv", default="", help="Optional CSV with columns: symbol, weight")

    p.add_argument("--run-ppo", action="store_true", help="Run PPO training (requires extra deps)")
    p.add_argument("--ppo-steps", type=int, default=100_000)

    p.add_argument("--out-dir", default="artifacts")
    return p.parse_args()


def _load_user_weights(path: str, symbols: list[str]) -> pd.Series | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    df = pd.read_csv(p)
    cols = {c.lower(): c for c in df.columns}
    if "symbol" not in cols or "weight" not in cols:
        return None
    w = df[[cols["symbol"], cols["weight"]]].copy()
    w.columns = ["symbol", "weight"]
    w["symbol"] = w["symbol"].astype(str).str.upper().str.strip()
    w = w.set_index("symbol")["weight"].astype(float)
    w = w.reindex(symbols).dropna()
    if len(w) == 0:
        return None
    w = w / w.sum()
    w.name = "weight"
    return w


def run_part_a(symbols: list[str], data_cfg: DataConfig, bt_cfg: BacktestConfig, user_weights_csv: str, out_dir: Path) -> dict:
    prices, source = load_prices(symbols, start=data_cfg.start, end=data_cfg.end, interval=data_cfg.interval, auto_adjust=data_cfg.auto_adjust)
    returns = prices_to_returns(prices)

    w_eq = equal_weight(symbols)
    w_ms = max_sharpe(returns, risk_free_rate_annual=bt_cfg.risk_free_rate_annual)
    w_hrp = hrp(returns)

    r_eq = backtest_rebalanced(returns, w_eq, rebalance=bt_cfg.rebalance, trading_cost_bps=bt_cfg.trading_cost_bps)
    r_ms = backtest_rebalanced(returns, w_ms, rebalance=bt_cfg.rebalance, trading_cost_bps=bt_cfg.trading_cost_bps)
    r_hrp = backtest_rebalanced(returns, w_hrp, rebalance=bt_cfg.rebalance, trading_cost_bps=bt_cfg.trading_cost_bps)
    r_bh = buy_and_hold(returns, w_eq)

    returns_map = {
        "Equal-Weight": r_eq,
        "Max-Sharpe": r_ms,
        "HRP": r_hrp,
        "Buy & Hold": r_bh,
    }

    user_w = _load_user_weights(user_weights_csv, symbols)
    if user_w is not None:
        returns_map["User Weights"] = backtest_rebalanced(returns, user_w, rebalance=bt_cfg.rebalance, trading_cost_bps=bt_cfg.trading_cost_bps)

    tbl = summary_table(returns_map, risk_free_rate_annual=bt_cfg.risk_free_rate_annual)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "quant_level2_summary.csv").write_text(tbl.reset_index().to_csv(index=False), encoding="utf-8")

    plot_written = False
    try:
        plot_dashboard(str(out_dir / "quant_dashboard.png"), equity_map={}, returns_map=returns_map)
        plot_written = True
    except Exception as e:
        print(f"Plot skipped ({e}). Install matplotlib+seaborn to enable dashboards.")

    return {
        "source": source,
        "weights": {"equal_weight": w_eq, "max_sharpe": w_ms, "hrp": w_hrp},
        "table": tbl,
        "plot_written": plot_written,
    }


def run_part_b_ppo(returns: pd.DataFrame, steps: int, trading_cost_bps: float) -> None:
    try:
        from stable_baselines3 import PPO
    except Exception:
        print("PPO optional deps not installed. Uncomment RL deps in requirements.txt and pip install -r requirements.txt")
        return

    from quant_agent.rl_env import RLEnvConfig, make_portfolio_env

    env = make_portfolio_env(returns, RLEnvConfig(trading_cost_bps=trading_cost_bps))
    model = PPO("MlpPolicy", env, verbose=0)
    model.learn(total_timesteps=steps)
    print(f"PPO training finished: {steps} steps")


def main() -> int:
    args = parse_args()

    symbols = [s.upper().strip() for s in args.symbols]
    data_cfg = DataConfig(start=args.start, end=args.end)
    bt_cfg = BacktestConfig(rebalance=args.rebalance, trading_cost_bps=args.trading_cost_bps, risk_free_rate_annual=args.risk_free)

    out_dir = Path(args.out_dir)

    res = run_part_a(symbols, data_cfg, bt_cfg, args.portfolio_weights_csv, out_dir)

    print(f"Data source: {res['source']}")
    print("\nWeights:")
    for k, w in res["weights"].items():
        print(f"- {k}:\n{w.sort_values(ascending=False).round(4).to_string()}")

    print("\nSummary:")
    print(res["table"].round(4).to_string())
    print(f"\nWrote: {out_dir / 'quant_level2_summary.csv'}")
    if res.get("plot_written"):
        print(f"Wrote: {out_dir / 'quant_dashboard.png'}")

    if args.run_ppo:
        # Re-load data quickly for PPO, consistent with Part A
        prices, _ = load_prices(symbols, start=data_cfg.start, end=data_cfg.end)
        returns = prices_to_returns(prices)
        run_part_b_ppo(returns=returns, steps=args.ppo_steps, trading_cost_bps=args.trading_cost_bps)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
