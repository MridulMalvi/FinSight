# Research and API guide

## Reproduce the audit and benchmarks

Install `requirements-v2-training.txt` under Python 3.12. Run `python -m pipelines.audit` to reparse the ten supplied CSV files and regenerate raw quality counts. The audit does not load bundled Joblib artifacts.

Run the same comparison used for the synthetic release in a fresh SQLite or PostgreSQL database:

```bash
python -m pipelines.market
python -m ml.research_train --compare-trees all --output evaluation/generated
```

The benchmark output contains the run identifier and exact partitions. To persist a simulation for a selected candidate:

```bash
python -m backtest.research --holdout evaluation/generated/holdout-20d.csv \
  --model MODEL_VERSION-20d --instrument DEMO:ATLAS \
  --threshold 0.43 --capital 100000 --fee-bps 10 --slippage-bps 5 --position-fraction 0.95
```

For the release build, repeat the replay for the three demo instruments and each horizon, then run `python -m pipelines.demo export --directory evaluation/generated`. This emits portable JSON used by the seeder. Models store coefficient arrays, scaling and calibration metadata. They require no executable deserialization.

To reproduce the non-synthetic benchmark, set `FINSIGHT_MODE=research` and point `FINSIGHT_DATABASE_URL` at a fresh local database. Run the following import for each of ASHOKLEY, BEL and POWERGRID, replacing SYMBOL in both arguments:

```bash
python -m pipelines.market --source csv --instrument XNSE:SYMBOL \
  --csv data/raw/SYMBOL_lifetime_historical.csv --start 2017-01-01 --end 2025-12-31
python -m ml.research_train --compare-trees all --instrument XNSE:ASHOKLEY \
  --instrument XNSE:BEL --instrument XNSE:POWERGRID --output evaluation/generated/archive
```

The versioned NSE calendar produced two missing sessions and three off-calendar bars per instrument for the benchmark. Gaps remain missing and can delay a valid feature vector. Corporate actions known only after the predicted session, original announcement timestamps, and provider data revisions are outside the archive's evidence. The trainer's offline evaluation assumes observed daily closes were available after the corresponding exchange close. Live inference requires both completed inputs and a forecast-time cutoff.

Use `python -m news.research --evaluate` for the labeled synthetic smoke set. `python -m news.research --rss` reads the configured approved feeds with bounded response size. Headline attribution uses an explicit instrument alias list. News features require both publication and ingestion before their cutoff. Multiple company matches result in neutral sentiment for that headline.

## Model lifecycle commands

```bash
python -m ml.research_registry promote MODEL_VERSION-5d
python -m ml.research_registry rollback 5
python -m ml.research_registry predict XNSE:BEL
python -m ml.research_monitor
```

Promotion requires a passing calibration gate and records the previous champion. A passing gate does not imply holdout improvement. The report includes precision and recall by class, macro F1, balanced accuracy, Brier score, log loss and ROC-AUC when each class is present. The multiclass Brier score uses the sum of squared probability errors over the three classes. Explainability uses signed, standardized logistic feature terms, with the intercept and calibrated scale stored in the artifact. Feature PSI compares recent rows with train-window bin counts. Probability PSI compares recent average class probabilities with calibration averages. The threshold is configurable and the minimum comparison size is 50 observations.

## API

All research routes use `/api/v2`. OpenAPI is available at `/docs`.

| Route | Response |
| --- | --- |
| `GET /instruments` | Active instrument catalog, latest completed session, source and freshness |
| `GET /market/{instrument}` | Bounded session OHLCV with the `before` cursor |
| `GET /indicators/{instrument}` | Feature values and definitions, matched benchmark comparison |
| `GET /predictions/{instrument}` | Forecasts, model versions, entropy, class contributions and matured outcomes. Use `history=true` for prior versions. |
| `GET /news/{instrument}` | Company-matched headlines with publication, acquisition, sentiment and attribution |
| `GET /sentiment/{instrument}` | 1-, 7- and 30-day sentiment statistics at the data cutoff |
| `GET /evaluation` | Candidate metrics and importance. Pass `version` for fold, instrument, period and regime detail. |
| `GET /backtests/{instrument}` | Saved simulations, their assumptions, transactions and daily equity |
| `GET /monitoring/{instrument}` | Batch history, champion versions and available drift or realized measurements |
| `GET, PUT, DELETE /watchlist` | Signed-in, owner-scoped watchlist. PUT and DELETE take an instrument path suffix. |
| `POST /assistant` | Signed-in research question with one or two instruments, measured sources and model interpretation |
| `POST /feedback` | Authenticated account feedback with a bounded payload |
| `POST /admin/promote/{version}`, `POST /admin/rollback/{horizon}` | Admin-only registry operations |

## Verification

`python -m pytest -q` uses fixture data and mocks external service calls. Set `FINSIGHT_TEST_POSTGRES_URL` to a **dedicated, disposable** PostgreSQL database for the PostgreSQL migration and API integration test. Set `FINSIGHT_RUN_LIVE_TESTS=true` to opt into live tests with `FINSIGHT_TEST_SUPABASE_TOKEN` or `OPENROUTER_API_KEY` configured as appropriate. OpenRouter uses the free router. The legacy FastAPI app still has its original entry point at `api.main` and its static HTML file is preserved. Use the v2 entry point for deployment. Existing SQLite accounts and model bundles are outside the v2 migration.
