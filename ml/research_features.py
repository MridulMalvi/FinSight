"""Point-in-time daily price features and calendar-defined targets."""
import numpy as np
import pandas as pd

from pipelines.catalog import CATALOG, sessions

FEATURE_VERSION = "daily-price-v1"
HORIZONS = {1: 0.008, 5: 0.018, 10: 0.028, 20: 0.042}
LABELS = ["DOWN", "NEUTRAL", "UP"]
FEATURES = [
    "return_1", "log_return", "return_5", "return_20", "lag_return_1", "volatility_20",
    "sma_distance", "ema_distance", "rsi", "macd", "macd_signal_gap", "bollinger_z",
    "atr_pct", "volume_change", "range_position", "momentum_10",
]
FEATURE_DEFINITIONS = {
    "return_1": "Close-to-close return over one exchange session",
    "log_return": "Log close-to-close return over one exchange session",
    "return_5": "Close return over five exchange sessions",
    "return_20": "Close return over twenty exchange sessions",
    "lag_return_1": "Previous session's one-session return",
    "volatility_20": "Sample standard deviation of twenty daily returns",
    "sma_distance": "Close relative to its twenty-session simple average",
    "ema_distance": "Close relative to its twenty-session exponential average",
    "rsi": "Fourteen-session exponentially weighted relative strength, scaled to [0, 1]",
    "macd": "Difference of twelve- and twenty-six-session EMAs divided by close",
    "macd_signal_gap": "Difference between price MACD and its nine-session EMA, divided by close",
    "bollinger_z": "Close distance from the twenty-session mean in rolling standard deviations",
    "atr_pct": "Fourteen-session average true range divided by close",
    "volume_change": "Log volume change using log(1 + volume)",
    "range_position": "Close within the rolling twenty-session high–low range",
    "momentum_10": "Close return over ten exchange sessions",
}


def rolling_features(bars: pd.DataFrame) -> pd.DataFrame:
    close = bars["close"]
    previous = close.shift()
    returns = close.pct_change(fill_method=None)
    mean = close.rolling(20).mean()
    sigma = close.rolling(20).std()
    ema = close.ewm(span=20, min_periods=20, adjust=False).mean()
    diff = close.diff()
    gain = diff.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = -diff.clip(upper=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rsi = gain.div(gain + loss).mask((gain == 0) & (loss == 0), 0.5)
    macd = close.ewm(span=12, min_periods=12, adjust=False).mean() - close.ewm(
        span=26, min_periods=26, adjust=False,
    ).mean()
    true_range = pd.concat([
        bars["high"] - bars["low"], (bars["high"] - previous).abs(), (bars["low"] - previous).abs(),
    ], axis=1).max(axis=1)
    high = bars["high"].rolling(20).max()
    low = bars["low"].rolling(20).min()
    return pd.DataFrame({
        "return_1": returns, "log_return": np.log(close).diff(),
        "return_5": close.pct_change(5, fill_method=None), "return_20": close.pct_change(20, fill_method=None),
        "lag_return_1": returns.shift(), "volatility_20": returns.rolling(20).std(),
        "sma_distance": close / mean - 1, "ema_distance": close / ema - 1, "rsi": rsi,
        "macd": macd / close, "macd_signal_gap": (macd - macd.ewm(span=9, min_periods=9, adjust=False).mean()) / close,
        "bollinger_z": ((close - mean) / sigma).mask(sigma == 0, 0),
        "atr_pct": true_range.rolling(14).mean() / close,
        "volume_change": np.log1p(bars["volume"]).diff(),
        "range_position": ((close - low) / (high - low)).mask(high == low, 0.5),
        "momentum_10": close.pct_change(10, fill_method=None),
    })


def build_panel(instrument_id: str, bars: pd.DataFrame) -> pd.DataFrame:
    """Use exchange sessions explicitly and reset rolling windows after discontinuities."""
    if bars.empty:
        return pd.DataFrame()
    bars = bars.copy()
    bars.index = pd.to_datetime(bars.pop("session_date"))
    if not bars.index.is_unique:
        raise ValueError("Duplicate market sessions")
    schedule = sessions(
        CATALOG[instrument_id], bars.index.min().date().isoformat(),
        (bars.index.max() + pd.Timedelta(days=65)).date().isoformat(),
    )
    panel = bars.reindex(schedule.index)
    panel["session_date"] = panel.index
    panel["market_close"] = schedule.market_close
    panel["instrument_id"] = instrument_id
    split = panel["split"].fillna(0).ne(0) & panel["split"].fillna(0).ne(1)
    unavailable = panel["close"].isna()
    groups = (split | unavailable).cumsum()
    chunks = [rolling_features(group) for _, group in panel.loc[~unavailable].groupby(groups[~unavailable])]
    feats = pd.concat(chunks).replace([np.inf, -np.inf], np.nan)
    return panel.join(feats)


def label_panel(panel: pd.DataFrame, horizon: int, threshold: float) -> pd.DataFrame:
    result = panel.copy()
    result["target_session"] = panel["session_date"].shift(-horizon)
    result["target_close_at"] = panel["market_close"].shift(-horizon)
    future = panel["close"].shift(-horizon)
    split = panel["split"].fillna(0).ne(0) & panel["split"].fillna(0).ne(1)
    no_crossing = split.astype(int).cumsum().shift(-horizon) == split.astype(int).cumsum()
    missing = panel["close"].isna().astype(int).cumsum()
    no_gap = missing.shift(-horizon) == missing
    result["realized_return"] = (future / panel["close"] - 1).where(no_crossing & no_gap)
    change = result["realized_return"]
    result["label"] = pd.Series(np.select([change < -threshold, change > threshold], [0, 2], default=1),
                               index=result.index).where(change.notna()).astype("Int64")
    return result


def chronological_blocks(frame: pd.DataFrame, test_fraction=0.2, calibration_fraction=0.15):
    dates = pd.Index(frame["session_date"].sort_values().unique())
    test_start = dates[int(len(dates) * (1 - test_fraction))]
    cal_start = dates[int(len(dates) * (1 - test_fraction - calibration_fraction))]
    train = frame.loc[(frame["session_date"] < cal_start) & (frame["target_session"] < cal_start)]
    calibration = frame.loc[frame["session_date"].ge(cal_start) & frame["target_session"].lt(test_start)]
    test = frame.loc[frame["session_date"].ge(test_start)]
    return train, calibration, test


def walk_forward(frame: pd.DataFrame, folds=3):
    dates = pd.Index(frame["session_date"].sort_values().unique())
    starts = np.linspace(len(dates) // 2, len(dates), folds + 1, dtype=int)
    for start, stop in zip(starts[:-1], starts[1:]):
        val_start = dates[start]
        train = frame.loc[frame["session_date"].lt(val_start) & frame["target_session"].lt(val_start)]
        validation = frame.loc[frame["session_date"].between(val_start, dates[stop - 1])]
        if len(train) and len(validation):
            yield train, validation
