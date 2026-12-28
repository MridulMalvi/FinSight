"""Market history reads shared by training and inference."""
import pandas as pd

from database.research import run


def get_bars(conn, instrument_id):
    result = run(conn, """SELECT session_date, open, high, low, close, volume, split, dividend,
        close_at, acquired_at, source FROM market_prices WHERE instrument_id = :id
        ORDER BY session_date DESC LIMIT 2600""", id=instrument_id)
    return pd.DataFrame(result.mappings().all(), columns=result.keys()).sort_values("session_date")
