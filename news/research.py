"""Company-aware headline processing with explicit availability timestamps."""
import argparse
import hashlib
import html
import json
import os
import re
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import urlsplit

from database.research import dump, get_engine, migrate, run, utc_now
from news.company_context import get_profile
from news.ingest import fetch_rss
from news.models import NewsArticle
from news.nlp import NewsAnalyzer
from pipelines.catalog import CATALOG, seed_catalog

VERSION = "finance-lexicon-v1"
DATASET = Path(__file__).resolve().parents[1] / "evaluation" / "datasets" / "labeled_news.json"


def normalize_title(title: str) -> str:
    return " ".join(re.findall(r"\w+", html.unescape(title).casefold()))


def plain_text(value: str, length: int) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", value)).split())[:length]


def company_aliases(instrument_id: str) -> set[str]:
    instrument = CATALOG[instrument_id]
    aliases = {instrument.name}
    if instrument.exchange == "XNSE" and instrument.kind == "equity":
        profile = get_profile(instrument_id.split(":")[1])
        aliases.add(profile["name"])
        ticker = instrument_id.split(":")[1]
        aliases.update({"BEL": ["Bharat Electronics Ltd"], "IOC": ["Indian Oil Corporation", "IndianOil"],
                        "POWERGRID": ["Power Grid Corporation"], "SUZLON": ["Suzlon"],
                        "IDBI": ["IDBI Bank Ltd"], "IRFC": ["Indian Railway Finance Corp"]}.get(ticker, []))
    return {alias for alias in aliases if len(alias) >= 3}


def analyze_headline(title: str, instrument_ids) -> dict:
    analyzer = NewsAnalyzer()
    matches = {}
    for instrument_id in instrument_ids:
        aliases = company_aliases(instrument_id)
        mentions = {alias for alias in aliases if re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", title, re.I)}
        provider_symbol = CATALOG[instrument_id].provider_symbol
        if provider_symbol and re.search(r"(?<!\w)" + re.escape(provider_symbol) + r"(?!\w)", title):
            mentions.add(provider_symbol)
        if mentions:
            matches[instrument_id] = max(mentions, key=lambda value: (len(value), value))
    # Multi-entity headlines are attributed, but their sentiment is ambiguous without clause parsing.
    analysis = analyzer.analyze(title)
    sentiment = analysis.sentiment if len(matches) == 1 else 0.0
    return {key: {"sentiment": sentiment, "relevance": 1.0, "importance": analysis.importance,
                  "event": analysis.event_type} for key in matches}


def upsert_articles(engine, articles, instrument_ids, source, *, acquired_at=None):
    acquired_at = acquired_at or utc_now()
    added = 0
    with engine.begin() as conn:
        if conn.dialect.name == "postgresql":
            run(conn, "SELECT pg_advisory_xact_lock(61239022)")
        since = (datetime.fromisoformat(acquired_at) - timedelta(days=14)).isoformat(timespec="seconds")
        recent = [(row.id, normalize_title(row.headline), row.url) for row in run(conn, """SELECT id, headline, url
            FROM financial_news WHERE published_at >= :since ORDER BY published_at DESC LIMIT 400""", since=since)]
        for article in list(articles)[:300]:
            if article.published_at is None or article.published_at.utcoffset() is None:
                continue
            published = article.published_at.astimezone(timezone.utc).isoformat(timespec="seconds")
            if published > acquired_at:
                continue
            title = plain_text(article.title, 300)
            title_key = normalize_title(title)
            if not title_key:
                continue
            related = analyze_headline(title, instrument_ids)
            if not related:
                continue
            url = article.url[:1024]
            try:
                parsed = urlsplit(url)
                if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username:
                    url = ""
            except ValueError:
                url = ""
            identifier = hashlib.sha256(title_key.encode()).hexdigest()
            for previous_id, previous_title, previous_url in recent:
                if (url and url == previous_url) or SequenceMatcher(None, title_key, previous_title).ratio() >= 0.95:
                    identifier = previous_id
                    break
            result = run(conn, """INSERT INTO financial_news
                VALUES (:id, :headline, :summary, :publisher, :url, :published, :acquired, :source)
                ON CONFLICT (id) DO NOTHING""", id=identifier, headline=title, summary=plain_text(article.summary, 800),
                publisher=plain_text(article.source, 100), url=url, published=published,
                acquired=acquired_at, source=source)
            if result.rowcount:
                recent.append((identifier, title_key, url))
                added += 1
            else:
                # A near-duplicate must not transfer its entity assessment to the original article.
                original = run(conn, "SELECT headline FROM financial_news WHERE id=:id", id=identifier).scalar_one()
                related = analyze_headline(original, instrument_ids)
            for instrument_id, fields in related.items():
                run(conn, """INSERT INTO news_sentiment VALUES
                    (:id, :instrument, :version, :sentiment, :relevance, :importance, :event)
                    ON CONFLICT (news_id, instrument_id, version) DO NOTHING""",
                    id=identifier, instrument=instrument_id, version=VERSION, **fields)
    return added


def available_news(conn, instrument, cutoff, *, since="", limit=40, offset=0):
    result = run(conn, """SELECT n.id,n.headline,n.summary,n.publisher,n.url,n.published_at,n.acquired_at,
        n.source,s.sentiment,s.relevance,s.importance,s.event FROM financial_news n JOIN news_sentiment s ON s.news_id=n.id
        WHERE s.instrument_id=:id AND s.version=:version AND n.published_at <= :cutoff
        AND n.acquired_at <= :cutoff AND n.published_at >= :since
        ORDER BY n.published_at DESC,n.id LIMIT :limit OFFSET :offset""",
        id=instrument, version=VERSION, cutoff=cutoff, since=since, limit=limit, offset=offset)
    return [dict(row) for row in result.mappings()]


def sentiment_windows(conn, instrument, cutoff):
    end = datetime.fromisoformat(cutoff)
    buckets = {}
    for days in (1, 7, 30):
        start = (end - timedelta(days=days)).isoformat(timespec="seconds")
        bucket = run(conn, """SELECT COUNT(*) AS article_count, AVG(s.sentiment) AS mean_sentiment,
            AVG(CASE WHEN s.sentiment > 0.1 THEN 1.0 ELSE 0.0 END) AS positive_ratio,
            AVG(CASE WHEN s.sentiment < -0.1 THEN 1.0 ELSE 0.0 END) AS negative_ratio,
            AVG(s.importance) AS mean_importance FROM news_sentiment s
            JOIN financial_news n ON s.news_id=n.id WHERE s.instrument_id=:id AND s.version=:version
            AND n.published_at BETWEEN :start AND :end AND n.acquired_at <= :end""",
            id=instrument, version=VERSION, start=start, end=cutoff).mappings().one()
        buckets[str(days)] = {key: float(value) if value is not None and key != "article_count" else value
                              for key, value in bucket.items()}
    short, long = buckets["7"]["mean_sentiment"], buckets["30"]["mean_sentiment"]
    return {"as_of": cutoff, "windows": buckets, "momentum_7_vs_30": short - long if short is not None and long is not None else None}


def fixture():
    return json.loads(DATASET.read_text(encoding="utf-8"))


def seed_news(engine):
    for sample in fixture():
        if not sample["instrument"]:
            continue
        published = datetime.fromisoformat(sample["published_at"])
        article = NewsArticle(title=sample["headline"], source="FinSight synthetic fixture", published_at=published)
        upsert_articles(engine, [article], ["DEMO:ATLAS", "DEMO:ORBIT"], "synthetic",
                        acquired_at=(published + timedelta(minutes=10)).isoformat(timespec="seconds"))


def evaluate():
    samples = fixture()
    scores = []
    for sample in samples:
        detected = analyze_headline(sample["headline"], ["DEMO:ATLAS", "DEMO:ORBIT"])
        expected = sample["instrument"]
        predicted = next(iter(detected)) if len(detected) == 1 else None
        value = detected.get(expected, {}).get("sentiment")
        sentiment = None if value is None else "positive" if value > 0.1 else "negative" if value < -0.1 else "neutral"
        scores.append({"headline": sample["headline"], "expected_instrument": expected, "predicted_instrument": predicted,
                       "expected_sentiment": sample["sentiment"], "predicted_sentiment": sentiment})
    labeled = [row for row in scores if row["expected_instrument"]]
    return {"scope": "hand-labeled synthetic headline smoke set", "cases": len(scores),
            "entity_correct": sum(row["expected_instrument"] == row["predicted_instrument"] for row in scores),
            "sentiment_cases": len(labeled),
            "sentiment_correct": sum(row["expected_sentiment"] == row["predicted_sentiment"] for row in labeled),
            "rows": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rss", action="store_true", help="Read operator-approved RSS URLs from FINSIGHT_RSS_URLS")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.evaluate:
        print(dump(evaluate()))
        return
    engine = get_engine()
    migrate(engine)
    seed_catalog(engine)
    if args.rss:
        if os.environ.get("FINSIGHT_MODE") != "research":
            parser.error("RSS ingestion requires FINSIGHT_MODE=research")
        urls = [url.strip() for url in os.environ.get("FINSIGHT_RSS_URLS", "").split(",") if url.strip()][:5]
        if not urls or any(urlsplit(url).scheme != "https" for url in urls):
            parser.error("Configure approved HTTPS RSS feeds")
        articles = fetch_rss(urls)
        print(dump({"added": upsert_articles(engine, articles, [key for key in CATALOG if not key.startswith("DEMO:")], "rss")}))
    else:
        seed_news(engine)


if __name__ == "__main__":
    main()
