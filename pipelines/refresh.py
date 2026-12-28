"""Scheduled market, optional news, outcome and batch inference workflow."""
import os
from datetime import date, datetime, timedelta, timezone

from database.research import dump, get_engine, migrate, prune_operational_records
from ml.research_monitor import reconcile
from ml.research_registry import predict_instrument
from news.research import fetch_rss, upsert_articles
from pipelines.catalog import CATALOG, seed_catalog
from pipelines.demo import seed
from pipelines.market import YahooPrices, ingest


def main():
    engine = get_engine()
    retention_days = int(os.environ.get("FINSIGHT_RETENTION_DAYS", "120"))
    if not 14 <= retention_days <= 365:
        raise ValueError("Operational retention must be between 14 and 365 days")
    cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat(timespec="seconds")
    if os.environ.get("FINSIGHT_MODE", "demo") == "demo":
        print(dump(seed(engine)))
        prune_operational_records(engine, cutoff)
        return
    migrate(engine)
    seed_catalog(engine)
    universe = list(dict.fromkeys(
        instrument.strip() for instrument in os.environ.get("FINSIGHT_REFRESH_INSTRUMENTS", "").split(",")
        if instrument.strip()
    ))
    if not universe or len(universe) > 12 or any(item not in CATALOG or item.startswith("DEMO:") for item in universe):
        raise ValueError("Configure 1–12 research instruments from the catalog")
    start, end = (date.today() - timedelta(days=730)).isoformat(), date.today().isoformat()
    prices = {}
    for item in universe:
        prices[item] = ingest(engine, YahooPrices(), CATALOG[item], start, end)
    forecasts = [predict_instrument(engine, item) for item, result in prices.items() if result["status"] == "success"]
    rss = [url.strip() for url in os.environ.get("FINSIGHT_RSS_URLS", "").split(",") if url.strip()][:5]
    news_result = {"added": 0}
    if rss:
        try:
            if not all(url.startswith("https://") for url in rss):
                raise ValueError("RSS URLs must use HTTPS")
            news_result = {"added": upsert_articles(engine, fetch_rss(rss), universe, "rss")}
        except Exception as error:
            news_result = {"error": type(error).__name__}
    print(dump({"price_runs": prices, "forecast_runs": forecasts, "news": news_result, "outcomes": reconcile(engine)}))
    prune_operational_records(engine, cutoff)
    if ("error" in news_result or any(result["status"] == "failed" for result in [*prices.values(), *forecasts])):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
