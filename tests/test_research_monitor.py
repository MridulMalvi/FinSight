from datetime import datetime, timezone
import pytest

from database.research import connect, migrate, run
from ml.research_monitor import reconcile
from ml.research_registry import promote, rollback
from pipelines.catalog import CATALOG, seed_catalog
from pipelines.market import SyntheticPrices, ingest


def test_outcome_is_written_after_target_close_only(tmp_path):
    engine = connect(f"sqlite:///{tmp_path / 'monitor.db'}")
    migrate(engine)
    seed_catalog(engine)
    ingest(engine, SyntheticPrices(), CATALOG["DEMO:ATLAS"], "2025-07-01", "2025-07-02",
           now=datetime(2025, 7, 2, 20, 1, tzinfo=timezone.utc))
    with engine.begin() as conn:
        run(conn, """INSERT INTO training_runs VALUES ('r','2025-07-01','fixture','{}','{}')""")
        run(conn, """INSERT INTO model_registry VALUES ('v','r',1,'v1','2025-07-01','{}',TRUE)""")
        prior = run(conn, """SELECT close FROM market_prices
            WHERE instrument_id='DEMO:ATLAS' AND session_date='2025-07-01'""").scalar_one()
        run(conn, """INSERT INTO predictions VALUES
            ('DEMO:ATLAS','2025-07-01','v','2025-07-01T21:00:00+00:00','2025-07-02','2025-07-02T20:00:00+00:00',
            :prior,0.01,0.2,0.4,0.4,'{}','{}')""", prior=prior)
    assert reconcile(engine, "2025-07-02T19:59:59+00:00") == 0
    assert reconcile(engine, "2025-07-02T20:00:00+00:00") == 0
    assert reconcile(engine, "2025-07-02T20:01:00+00:00") == 1
    assert reconcile(engine, "2025-07-02T20:02:00+00:00") == 0


def test_promote_and_rollback_keep_history(tmp_path):
    engine = connect(f"sqlite:///{tmp_path / 'registry.db'}")
    migrate(engine)
    with engine.begin() as conn:
        run(conn, "INSERT INTO training_runs VALUES ('run','2025-01-01','demo','{}','{}')")
        for version, eligible in (("first", True), ("second", True), ("blocked", False)):
            run(conn, "INSERT INTO model_registry VALUES (:v,'run',5,'v1','2025-01-01','{}',:eligible)",
                v=version, eligible=eligible)
    promote(engine, "first")
    with pytest.raises(ValueError):
        promote(engine, "blocked")
    promote(engine, "second")
    rollback(engine, 5)
    with engine.connect() as conn:
        assert run(conn, "SELECT version FROM champions WHERE horizon=5").scalar_one() == "first"
        assert run(conn, "SELECT COUNT(*) FROM model_promotions").scalar_one() == 3
