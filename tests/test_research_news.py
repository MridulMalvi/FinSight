from database.research import connect, migrate
from news.research import available_news, evaluate, seed_news
from pipelines.catalog import seed_catalog


def test_news_must_be_published_and_acquired_and_relevant(tmp_path):
    engine = connect(f"sqlite:///{tmp_path / 'news.db'}")
    migrate(engine)
    seed_catalog(engine)
    seed_news(engine)
    seed_news(engine)
    with engine.connect() as conn:
        assert not available_news(conn, "DEMO:ATLAS", "2025-12-18T16:05:00+00:00")
        assert not available_news(conn, "DEMO:ORBIT", "2025-12-18T18:00:00+00:00")
        assert len(available_news(conn, "DEMO:ATLAS", "2025-12-18T16:10:00+00:00")) == 1
    assert evaluate()["entity_correct"] == 10
