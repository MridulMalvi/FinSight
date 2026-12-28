"""Long-only historical replay using predictions released after session close."""
import argparse
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from database.research import dump, get_engine, run, utc_now
from ml.research_data import get_bars
from pipelines.catalog import CATALOG, sessions


@dataclass(frozen=True)
class Assumptions:
    initial_capital: float = 100_000.0
    up_threshold: float = 0.43
    holding_sessions: int = 5
    fee_bps: float = 10
    slippage_bps: float = 5
    position_fraction: float = 0.95

    def validate(self):
        if not np.isfinite(list(asdict(self).values())).all():
            raise ValueError("Assumptions must be finite")
        if not (self.initial_capital > 0 and 0 < self.up_threshold <= 1 and 1 <= self.holding_sessions <= 60
                and 0 <= self.fee_bps <= 100 and 0 <= self.slippage_bps <= 100
                and 0 < self.position_fraction <= 1):
            raise ValueError("Invalid simulation assumptions")


def simulate(bars: pd.DataFrame, signals: pd.DataFrame, settings: Assumptions, benchmark=None,
             expected_sessions=None):
    settings.validate()
    prices = bars.sort_values("session_date").set_index("session_date")
    if prices.empty or not prices.index.is_unique or not signals.session_date.is_unique:
        raise ValueError("Prices and signals require unique sessions")
    if not np.isfinite(prices[["open", "close"]]).all().all() or (prices[["open", "close"]] <= 0).any().any():
        raise ValueError("Missing or invalid execution price; gaps are not imputed")
    if not np.isfinite(signals.up).all() or not signals.up.between(0, 1).all():
        raise ValueError("Signal probabilities must lie in [0, 1]")
    if expected_sessions is not None and list(prices.index) != list(expected_sessions):
        raise ValueError("Price history must cover every exchange session in the simulation")
    if benchmark is not None:
        benchmark = benchmark.set_index("session_date").reindex(prices.index)
        if (benchmark[["open", "close"]].isna() | (benchmark[["open", "close"]] <= 0)).any().any():
            raise ValueError("Missing benchmark prices in replay period")
    decisions = signals.set_index("session_date")["up"]
    cash = settings.initial_capital
    shares = 0
    fee_rate = settings.fee_bps / 10_000
    slippage = settings.slippage_bps / 10_000
    trades, curve, completed = [], [], []
    costs = 0.0
    entry_value = 0.0
    pending_date = None
    exit_at = 0
    benchmark_open = None
    anchor = None
    for i, (day, bar) in enumerate(prices.iterrows()):
        if "split" in bar and pd.notna(bar["split"]) and bar["split"] not in (0, 1):
            raise ValueError("Split detected; simulation requires a normalized, split-free window")
        if benchmark is not None and i == 1:
            benchmark_open = float(benchmark.loc[day, "open"])
        if i == 1:
            anchor = bar.open
        if shares and i >= exit_at:
            execution = bar.open * (1 - slippage)
            fees = shares * execution * fee_rate
            proceeds = shares * execution - fees
            cash += proceeds
            costs += fees + shares * (bar.open - execution)
            completed.append(proceeds - entry_value)
            trades.append({"session": day, "side": "sell", "shares": shares, "price": execution,
                           "fee": fees, "pnl": proceeds - entry_value})
            shares = 0
        if pending_date is not None and not shares:
            execution = bar.open * (1 + slippage)
            shares = int(cash * settings.position_fraction / (execution * (1 + fee_rate)))
            if shares:
                fees = shares * execution * fee_rate
                entry_value = shares * execution + fees
                cash -= entry_value
                costs += fees + shares * (execution - bar.open)
                exit_at = i + settings.holding_sessions
                trades.append({"session": day, "side": "buy", "signal_session": pending_date,
                               "shares": shares, "price": execution, "fee": fees})
        equity = cash + shares * bar.close
        benchmark_value = settings.initial_capital
        if benchmark_open is not None:
            benchmark_value *= float(benchmark.loc[day, "close"]) / benchmark_open
        elif anchor is not None:
            benchmark_value *= bar.close / anchor
        curve.append({"session": day, "equity": equity, "benchmark": benchmark_value})
        pending_date = day if not shares and decisions.get(day, 0) >= settings.up_threshold else None
    values = np.array([point["equity"] for point in curve])
    drawdown = values / np.maximum.accumulate(values) - 1
    daily = np.diff(values) / values[:-1]
    deviation = float(daily.std(ddof=1)) if len(daily) > 1 else 0.0
    for point, decline in zip(curve, drawdown):
        point["drawdown"] = float(decline)
    return {
        "assumptions": asdict(settings), "coverage": {"start": prices.index[0], "end": prices.index[-1],
        "sessions": len(prices), "signal_count": len(signals)},
        "limitations": ["Long-only single instrument, whole shares, no leverage",
                        "Entry at next session open; exit after fixed holding sessions at an open",
                        "Fees and slippage on both sides; benchmark gross of costs",
                        "No dividends, taxes or liquidity model; final open position marked to market",
                        "Annualized with 252 sessions, risk-free rate 0, fixed instrument universe"],
        "metrics": {"cumulative_return": float(values[-1] / settings.initial_capital - 1),
                    "benchmark_return": float(curve[-1]["benchmark"] / settings.initial_capital - 1),
                    "max_drawdown": float(drawdown.min()), "volatility": deviation * np.sqrt(252),
                    "sharpe": float(daily.mean() / deviation * np.sqrt(252)) if deviation > 0 else None,
                    "win_rate": float(np.mean(np.array(completed) > 0)) if completed else None,
                    "closed_trades": len(completed), "costs": costs, "open_position_shares": shares},
        "equity": curve, "transactions": trades,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--instrument", default="DEMO:ATLAS", choices=CATALOG)
    parser.add_argument("--model", required=True)
    parser.add_argument("--threshold", type=float, default=0.43)
    parser.add_argument("--capital", type=float, default=100_000)
    parser.add_argument("--fee-bps", type=float, default=10)
    parser.add_argument("--slippage-bps", type=float, default=5)
    parser.add_argument("--position-fraction", type=float, default=0.95)
    args = parser.parse_args()
    engine = get_engine()
    if not args.holdout.is_file() or args.holdout.stat().st_size > 5_000_000:
        parser.error("The holdout must be an existing CSV no larger than 5 MB")
    signals = pd.read_csv(args.holdout)
    signals = signals.loc[signals.instrument_id.eq(args.instrument)]
    if signals.empty:
        parser.error("No matching holdout forecasts")
    with engine.connect() as conn:
        model = run(conn, "SELECT horizon FROM model_registry WHERE version=:version", version=args.model).scalar()
        if model is None:
            parser.error("Unknown model version")
        bars = get_bars(conn, args.instrument)
        start, end = signals.session_date.min(), signals.target_session.max()
        bars = bars.loc[bars.session_date.between(start, end)]
        benchmark = None
        if args.instrument.startswith("DEMO:"):
            benchmark = get_bars(conn, "DEMO:MARKET")
    schedule = sessions(CATALOG[args.instrument], start, end).index.strftime("%Y-%m-%d")
    settings = Assumptions(args.capital, args.threshold, model, args.fee_bps, args.slippage_bps, args.position_fraction)
    result = simulate(bars, signals, settings, benchmark, schedule)
    result["benchmark_instrument"] = "DEMO:MARKET" if benchmark is not None else args.instrument
    result["prediction_source"] = "Offline chronological holdout replay"
    config = dump([args.model, args.instrument, asdict(settings), start, end,
                   hashlib.sha256(args.holdout.read_bytes()).hexdigest()])
    identifier = hashlib.sha256(config.encode()).hexdigest()[:20]
    with engine.begin() as conn:
        run(conn, """INSERT INTO backtest_runs VALUES (:id, :version, :instrument, :at, :result)
            ON CONFLICT (id) DO NOTHING""", id=identifier, version=args.model,
            instrument=args.instrument, at=utc_now(), result=dump(result))
    print(dump({"id": identifier, **result["metrics"]}))


if __name__ == "__main__":
    main()
