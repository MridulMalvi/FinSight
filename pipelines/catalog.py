"""Catalog identifiers separate the venue from provider-specific symbols."""
from dataclasses import dataclass, asdict
from functools import lru_cache

import pandas_market_calendars as calendars

from database.research import run


@dataclass(frozen=True)
class Instrument:
    id: str
    name: str
    exchange: str
    calendar: str
    timezone: str
    currency: str
    kind: str
    provider_symbol: str | None = None


CATALOG = {item.id: item for item in [
    Instrument("XNSE:BEL", "Bharat Electronics", "XNSE", "NSE", "Asia/Kolkata", "INR", "equity", "BEL.NS"),
    Instrument("XNSE:GOLDBEES", "Gold BeES ETF", "XNSE", "NSE", "Asia/Kolkata", "INR", "etf", "GOLDBEES.NS"),
    Instrument("XNSE:NIFTY50", "Nifty 50", "XNSE", "NSE", "Asia/Kolkata", "INR", "index", "^NSEI"),
    Instrument("XNYS:SP500", "S&P 500", "XNYS", "NYSE", "America/New_York", "USD", "index", "^GSPC"),
    Instrument("ARCX:SPY", "SPDR S&P 500 ETF", "ARCX", "NYSE", "America/New_York", "USD", "etf", "SPY"),
    Instrument("DEMO:ATLAS", "Atlas Manufacturing", "DEMO", "NYSE", "America/New_York", "USD", "equity"),
    Instrument("DEMO:ORBIT", "Orbit Technology", "DEMO", "NYSE", "America/New_York", "USD", "equity"),
    Instrument("DEMO:MARKET", "Sample Market Index", "DEMO", "NYSE", "America/New_York", "USD", "index"),
]}

for symbol, name, kind in [
    ("ASHOKLEY", "Ashok Leyland", "equity"), ("HUDCO", "HUDCO", "equity"),
    ("IDBI", "IDBI Bank", "equity"), ("IOC", "Indian Oil", "equity"),
    ("IRFC", "Indian Railway Finance Corporation", "equity"), ("MID150BEES", "Midcap 150 ETF", "etf"),
    ("POWERGRID", "Power Grid Corporation", "equity"), ("SUZLON", "Suzlon Energy", "equity"),
]:
    CATALOG[f"XNSE:{symbol}"] = Instrument(
        f"XNSE:{symbol}", name, "XNSE", "NSE", "Asia/Kolkata", "INR", kind, f"{symbol}.NS",
    )


@lru_cache(maxsize=8)
def venue_calendar(name: str):
    return calendars.get_calendar(name)


def sessions(instrument: Instrument, start: str, end: str):
    return venue_calendar(instrument.calendar).schedule(start_date=start, end_date=end)


def seed_catalog(engine) -> None:
    with engine.begin() as conn:
        for instrument in CATALOG.values():
            run(conn, """INSERT INTO instruments
                (id, name, exchange, calendar, timezone, currency, kind, provider_symbol)
                VALUES (:id, :name, :exchange, :calendar, :timezone, :currency, :kind, :provider_symbol)
                ON CONFLICT (id) DO NOTHING""", **asdict(instrument))
