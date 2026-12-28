# FinSight AI 2.0

FinSight is a financial research workspace for historical market data, company news, probabilistic direction forecasts and offline strategy evaluation. It makes the data source, forecast horizon, model version, test period and simulation assumptions visible alongside the results.

![FinSight market overview with synthetic data](docs/screenshots/market-overview.png)

## Run the demo

Use Python 3.12 and Node.js 24. The demo starts with synthetic, fixed-seed prices and fictional headlines. A local SQLite database stores the records. The demo needs no API key, downloads no market data and performs no training on startup.

```bash
python -m venv .venv
# Activate .venv for your shell.
python -m pip install -r requirements-v2.txt
python -m pipelines.demo
python -m uvicorn api.v2:app --host 127.0.0.1 --port 8000
```

In another terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open [the workspace](http://localhost:5173) or [the OpenAPI explorer](http://localhost:8000/docs). For the Docker Compose demo, set `LOCAL_POSTGRES_PASSWORD` to a randomly generated URL-safe value in your shell or local `.env`. Run `docker compose up --build` and open [the containerized frontend](http://localhost:4173). Supabase settings enable sign-in, private watchlists and role-restricted model operations. The assistant also requires an OpenRouter key.

## System architecture

```mermaid
flowchart LR
    CSV[Local CSV] --> Job[Scheduled or manual ingestion]
    YF[Operator-enabled Yahoo] --> Job
    RSS[Approved RSS] --> Job
    Demo[Synthetic fixture] --> Job
    Job --> Validate[Exchange calendar and data quality]
    Validate --> Store[(PostgreSQL or local SQLite)]
    Validate --> Quality[Run logs and quality reports] --> Store
    Store --> Offline[Local CPU training and evaluation]
    Offline --> Registry[Model registry and portable artifacts] --> Store
    Store --> Batch[Batch inference and outcome reconciliation] --> Store
    Store --> API[FastAPI v2]
    Auth[Supabase Auth] --> API
    API --> Web[React and TypeScript workspace]
    API --> Free[OpenRouter free router]
```

```mermaid
flowchart LR
    Bars[Validated completed sessions] --> Features[Causal feature windows]
    Features --> Labels[Exact exchange-session labels]
    Labels --> Fold[Purged expanding-window evaluation]
    Fold --> Fit[Fit selected portable candidate]
    Fit --> Cal[Separate temperature calibration]
    Cal --> Gate[Development-set eligibility]
    Cal --> Test[Untouched test and simulation]
    Gate --> Manual[Manual promotion or rollback]
    Manual --> Forecast[Batch forecast and feature terms]
    Forecast --> Realized[Reconcile after maturity]
    Realized --> Monitor[Accuracy, Brier and drift monitoring]
```

The market store is keyed by instrument and exchange session. Provider adapters handle the input format. Ingestion preserves acquisition and market-close timestamps, records the processing version and quarantines conflicting sessions. Missing trading sessions are counted and remain missing. A Yahoo refresh overlaps the last accepted watermark by seven days to accommodate recent corrections. Schema changes are versioned SQL. The hosted API uses PostgreSQL with a bounded connection pool.

| Storage | Tables |
| --- | --- |
| Catalog and observations | `instruments`, `market_prices`, `financial_news`, `news_sentiment` |
| Processing and operations | `technical_features`, `pipeline_runs`, `data_quality_reports`, `inference_runs` |
| Model and assessment | `training_runs`, `model_registry`, `champions`, `model_promotions`, `predictions`, `realized_outcomes`, `backtest_runs`, `evaluation_metrics` |
| User data and request budgets | `users`, `watchlists`, `alerts`, `user_feedback`, `api_quotas` |

The PostgreSQL schema is private by default. RLS is enabled on user-owned tables. The API verifies bearer tokens with Supabase and scopes account queries by the verified user ID. The schema owner is used for server connections. No direct browser access to the research database is required.

## Evaluation

Each horizon predicts DOWN, NEUTRAL or UP from session-close price features. The fixed thresholds are ±0.8%, ±1.8%, ±2.8% and ±4.2% for 1, 5, 10 and 20 sessions. Thresholds can be supplied before training. The trainer splits all instruments by date, purges labels that cross the next partition, fits scaling and selects the logistic feature set inside expanding folds, then learns a temperature on a later calibration window. A separate holdout scores the calibrated probabilities. The median train-window volatility defines the regime breakdown.

The trainer compares the majority prior, one-session momentum, logistic variants, Random Forest, XGBoost, LightGBM and a 55/45 booster ensemble. Logistic variants are eligible for portable deployment. Their pre-test gate requires at least 100 calibration observations, log loss no worse than the majority prior and macro F1 at least as high. Promotion is manual. For example, the 20-session archive candidate cleared its development gate but lost to the majority prior on holdout log loss.

| Horizon | Archive rows | Archive accuracy | Archive macro F1 | Archive log loss | Archive prior log loss | Synthetic accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 session | 1,275 | 43.14% | 0.288 | 1.075 | 1.087 | 43.67% |
| 5 sessions | 1,272 | 42.85% | 0.304 | 1.077 | 1.089 | 40.44% |
| 10 sessions | 1,266 | 42.73% | 0.272 | 1.072 | 1.082 | 43.76% |
| 20 sessions | 1,254 | 41.39% | 0.290 | 1.087 | 1.079 | 44.67% |

The archive benchmark uses ASHOKLEY, BEL and POWERGRID CSVs for January 2017 through December 2025. The holdout starts from March to April 2024 depending on horizon and ends in December 2025. The synthetic benchmark uses three fictional instruments with 1,255 US exchange sessions per instrument. Exact periods, model comparisons, Brier scores, ROC-AUC, class reports, confusion matrices and reliability bins appear in the measured reports. [Archive benchmark](evaluation/archive_benchmark.json) · [Synthetic benchmark](evaluation/demo/benchmark.json) · [Archive input quality](evaluation/archive_quality.json)

![Model evaluation with a held-out confusion matrix and calibration diagram](docs/screenshots/model-evaluation.png)

The baseline news classifier matched 10 of 10 entities and 7 of 8 sentiment labels on a small, hand-labeled fictional smoke set. This measures fixture correctness only. The underlying sentiment engine is lexicon-based and the company assignment requires a matched name or alias. Publication and acquisition must both precede a research cutoff. [News smoke results](evaluation/news_smoke.json)

## Simulation and monitoring

The simulator reads held-out forecasts and places simulated orders at the next session's open. It uses whole shares, one long position, a holding period in exchange sessions, and a configurable position cap, fee and slippage on both sides. It rejects incomplete execution calendars and ranges with declared splits. It marks equity daily, stores a gross buy-and-hold benchmark and reports drawdown, costs, volatility, Sharpe ratio and closed-trade win rate. The published Atlas 20-session synthetic replay returned 3.73% against a 15.17% synthetic benchmark over its recorded holdout, with two closed trades. The fixture demonstrates the mechanics and uses a fixed, selected universe.

The registry stores dataset fingerprints, periods, thresholds, package versions, model coefficients and calibration. Inference returns class logit contributions and normalized entropy. Realized outcomes require the exact target close, a complete price path and an elapsed horizon. Monitoring reports failures, missing-feature rates, prediction and feature PSI, and changes in realized accuracy and Brier score when there are enough observations.

## Data and operating limits

The published portfolio demo packages original synthetic data, fictional headlines and benchmarks. The archive data and earlier app remain available for local research. Check the rights of every non-synthetic source before enabling ingestion or redistribution. The archive's point-in-time revision history and corporate-action coverage are unknown. The pipeline stores reported splits, dividends and adjusted closes, excludes known split crossings, and uses close prices for directional labels. It does not use retrospectively adjusted prices to build features.

The model uses price-derived inputs. The application exposes benchmark comparisons and news aggregates separately; the benchmarks do not establish an out-of-sample benefit from putting those signals into the model. The assistant uses bounded database observations, displays source timestamps and is limited to OpenRouter's free router. Provider capacity, data coverage, model training and verification limitations are listed in the deployment and implementation notes.

## Development and deployment

- [API and reproducibility guide](docs/research.md)
- [Zero-budget deployment with Supabase, Render, Cloudflare Pages and GitHub Actions](docs/deployment.md)
- [Implementation plan and audit](IMPLEMENTATION_PLAN.md)
- [Portfolio bullets and technical interview questions](docs/interview.md)

```bash
python -m pip install -r requirements-v2-dev.txt
python -m pytest -q
python -m pipelines.audit
cd frontend
npm ci
npm run lint
npm run build
```

FinSight is for historical research and education. Forecast probabilities and simulated results are uncertain, and the application has no brokerage connection.

Charts by [TradingView Lightweight Charts](https://www.tradingview.com/lightweight-charts/).
