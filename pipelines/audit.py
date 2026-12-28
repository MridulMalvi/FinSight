"""Reproduce the archive audit without opening its model or database files."""
import json
from pathlib import Path

from ingestion.csv_provider import CSVMarketDataProvider
from pipelines.quality import validate_bars

ROOT = Path(__file__).resolve().parents[1]


def main():
    reports = {}
    for path in sorted((ROOT / "data/raw").glob("*_lifetime_historical.csv")):
        raw = CSVMarketDataProvider().read_raw(str(path))
        _, reports[path.name] = validate_bars(raw)
    print(json.dumps({"scope": "bundled CSVs; calendar completeness not measured", "files": reports}, indent=2))


if __name__ == "__main__":
    main()
