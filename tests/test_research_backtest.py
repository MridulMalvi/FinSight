import pandas as pd

from backtest.research import Assumptions, simulate


def test_execute_next_open_and_only_credit_known_equity():
    bars = pd.DataFrame({"session_date": ["2025-01-02", "2025-01-03", "2025-01-06"],
                         "open": [10, 11, 13], "close": [10, 12, 15]})
    signals = pd.DataFrame({"session_date": ["2025-01-02"], "up": [0.9]})
    settings = Assumptions(initial_capital=100, holding_sessions=1, fee_bps=0, slippage_bps=0)
    result = simulate(bars, signals, settings)
    assert result["transactions"][0]["session"] == "2025-01-03"
    assert result["transactions"][0]["price"] == 11
    assert result["transactions"][1]["session"] == "2025-01-06"
    altered = bars.copy()
    altered.loc[2, ["open", "close"]] *= 10
    assert simulate(altered, signals, settings)["equity"][:2] == result["equity"][:2]
