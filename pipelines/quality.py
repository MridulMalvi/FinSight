"""Validate daily bars before any deduplication or transformation."""
import numpy as np
import pandas as pd

from ingestion.csv_provider import REQUIRED

PRICES = ["open", "high", "low", "close"]


def session_dates(values: pd.Series, exchange_timezone: str = "UTC") -> pd.Series:
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        return values.dt.tz_convert(exchange_timezone).dt.tz_localize(None).dt.normalize()
    if pd.api.types.is_datetime64_dtype(values.dtype):
        return values.dt.normalize()
    strings = values.astype("string")
    offset_aware = strings.str.contains(r"[T ].*(?:Z|[+-]\d{2}:?\d{2})$", case=False, na=False)
    local = pd.to_datetime(strings.where(~offset_aware), format="mixed", errors="coerce").dt.normalize()
    if offset_aware.any():
        aware = pd.to_datetime(strings[offset_aware], format="mixed", errors="coerce", utc=True)
        local.loc[offset_aware] = aware.dt.tz_convert(exchange_timezone).dt.tz_localize(None).dt.normalize()
    return local


def validate_bars(raw: pd.DataFrame, sessions=None, exchange_timezone: str = "UTC") -> tuple[pd.DataFrame, dict]:
    missing_columns = sorted(set(REQUIRED) - set(raw.columns))
    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")
    optional = [name for name in ("adj_close", "dividend", "split") if name in raw]
    bars = raw[REQUIRED + optional].copy()
    bars["date"] = session_dates(bars["date"], exchange_timezone)
    numeric = REQUIRED[1:] + optional
    bars[numeric] = bars[numeric].apply(pd.to_numeric, errors="coerce")
    missing = bars[REQUIRED].isna().any(axis=1)
    invalid = (
        ~np.isfinite(bars[REQUIRED[1:]]).all(axis=1)
        | (bars[PRICES] <= 0).any(axis=1)
        | (bars["high"] < bars[["open", "close", "low"]].max(axis=1))
        | (bars["low"] > bars[["open", "close", "high"]].min(axis=1))
        | (bars["volume"] < 0)
        | (bars["volume"] % 1 != 0)
    ) & ~missing
    off_calendar = bars["date"].notna() & ~bars["date"].isin(sessions) if sessions is not None else pd.Series(False, index=bars.index)
    usable = bars.loc[~(missing | invalid | off_calendar)].copy()
    for col in optional:
        minimum = 0 if col != "adj_close" else np.nextafter(0.0, 1.0)
        usable[col] = usable[col].where(np.isfinite(usable[col]) & (usable[col] >= minimum))
    duplicate_count = int(usable.duplicated("date").sum())
    unique = usable.drop_duplicates()
    conflict = unique.duplicated("date", keep=False)
    clean = unique.loc[~conflict].sort_values("date").reset_index(drop=True)
    missing_sessions = pd.DatetimeIndex([]) if sessions is None else sessions.difference(clean["date"])
    move = clean["close"].pct_change(fill_method=None)
    report = {
        "received": len(raw), "accepted": len(clean), "missing_rows": int(missing.sum()),
        "invalid_rows": int(invalid.sum()), "off_calendar_rows": int(off_calendar.sum()),
        "duplicate_rows": duplicate_count, "conflicting_sessions": int(unique.loc[conflict, "date"].nunique()),
        "missing_sessions": len(missing_sessions) if sessions is not None else None,
        "missing_session_examples": missing_sessions.strftime("%Y-%m-%d").tolist()[:25],
        "completeness": len(clean) / len(sessions) if sessions is not None and len(sessions) else None,
        "large_move_flags": int((move.abs() > 0.25).sum()),
        "first_session": str(clean["date"].min().date()) if len(clean) else None,
        "last_session": str(clean["date"].max().date()) if len(clean) else None,
    }
    return clean, report
