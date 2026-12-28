from datetime import datetime, timezone

import pandas as pd

from database.research import connect, migrate, run
from pipelines.catalog import CATALOG, seed_catalog
from pipelines.market import SyntheticPrices, ingest
from pipelines.quality import validate_bars


def test_duplicate_and_invalid_bars_are_visible():
    base = {"date": "2025-01-02", "open": 3, "high": 5, "low": 2, "close": 4, "volume": 0}
    rows = [base, base, {**base, "date": "2025-01-03", "open": 0}]
    valid, report = validate_bars(pd.DataFrame(rows))
    assert len(valid) == 1
    assert report["duplicate_rows"] == report["invalid_rows"] == 1


def test_conflicting_bars_are_quarantined():
    base = {"date": "2025-01-02", "open": 3, "high": 5, "low": 2, "close": 4, "volume": 2}
    valid, report = validate_bars(pd.DataFrame([base, {**base, "close": 3}]))
    assert valid.empty
    assert report["conflicting_sessions"] == 1


def test_idempotency_and_provider_failure(tmp_path):
    engine = connect(f"sqlite:///{tmp_path / 'test.db'}")
    migrate(engine)
    migrate(engine)
    seed_catalog(engine)
    instrument = CATALOG["DEMO:ATLAS"]
    now = datetime(2025, 7, 5, tzinfo=timezone.utc)
    for _ in range(2):
        assert ingest(engine, SyntheticPrices(), instrument, "2025-07-01", "2025-07-04", now=now)["accepted"] == 3

    class Unavailable:
        source = "offline"

        def fetch(self, instrument, start, end):
            raise TimeoutError

    assert ingest(engine, Unavailable(), instrument, "2025-07-01", "2025-07-04", now=now)["status"] == "failed"
    with engine.connect() as conn:
        assert run(conn, "SELECT COUNT(*) FROM market_prices").scalar() == 3
        assert run(conn, "SELECT COUNT(*) FROM pipeline_runs").scalar() == 3
