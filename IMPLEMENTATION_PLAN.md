# FinSight AI 2.0 implementation plan

## Repository audit

The supplied workspace was a source archive. Its contents matched upstream commit `0faada7` before the audit changes. It contains a FastAPI application, a single HTML/JavaScript dashboard, SQLAlchemy access to SQLite or MySQL, local CSV and Yahoo price providers, company-aware financial news processing, and bundled Joblib artifacts. The data directory contains ten instrument CSVs, a sample news CSV, cached news and two SQLite files. No notebooks, automated tests, workflows or frontend build manifest were present.

| Area | Finding | Proposed change |
| --- | --- | --- |
| Price ingestion | The CSV parser skips a fixed two lines for one format even when data begins on the second line. It drops missing and duplicate rows before quality reporting. Some source bars contain zero opens. | Preserve parsing provenance, report rejected rows, validate OHLCV against instrument metadata and flag missing sessions. |
| Model evaluation | The legacy final split is passed to both boosters for early stopping. Row-based folds can split observations for one date and do not purge overlapping labels. Horizon endpoints are observed rows. | Split on grouped dates, purge by actual target session, fit all transformations inside each fold and reserve an untouched test period. |
| News availability | The legacy daily merge accepts articles without a publication timestamp. Inference can adjust probabilities after the model call, outside its calibration process. | Require timestamps and verified entity relevance, aggregate by availability, and evaluate news features before adding them to promoted forecasts. |
| Authentication and data access | Startup can create a predictable administrator, browser code stores credentials, and some API requests accept filesystem paths. CORS is broad. | Use Supabase bearer verification for the new service, enforce resource ownership and bound public requests to catalog identifiers. Keep legacy routes outside the deployment entry point. |
| Artifacts | Legacy prediction loads Joblib bundles. Bundle provenance and reported calibration have not been verified. | Store portable JSON or native model artifacts with versioned metadata. |
| Backtesting | Legacy simulation enters at the signal close and credits an entire holding-period return immediately. | Execute after the signal, mark holdings each session, account for fees and slippage, and compare to a benchmark. |
| UI | Legacy dashboard is a single static file with no reproducible build or automated checks. | Preserve the legacy source and add an API-driven React workspace. |

## Baseline and verification

The legacy scores in the README are not usable as holdout evidence because of test-set reuse. The baseline audit measured 47,087 rows across ten supplied CSVs. It accepted 46,818 and rejected 269 invalid OHLCV rows. It detected zero duplicates. Calendar completeness was outside that raw archive baseline. See [archive quality results](evaluation/archive_quality.json), reproduced by `python -m pipelines.audit`. Hosted data defaults to an explicitly labeled synthetic fixture.

The upstream history was restored and the local implementation branch is `feature/finsight-ai-v2`.

## Proposed architecture

```mermaid
flowchart LR
    Sources[CSV, approved Yahoo or RSS, synthetic fixture] --> ETL[Validate and record provenance]
    ETL --> DB[(Supabase PostgreSQL)]
    DB --> Research[Point-in-time features and chronological evaluation]
    Research --> Registry[Versioned artifacts and metrics]
    Registry --> API[FastAPI v2]
    DB --> API
    API --> UI[React dashboard]
    Auth[Supabase Auth] --> API
    API --> Router[OpenRouter free router]
```

## Implementation milestones

1. Audit source, measure CSV coverage and document baseline limitations.
2. Add instrument metadata, quality checks, incremental ingestion and PostgreSQL migrations.
3. Build point-in-time features and purged walk-forward evaluation.
4. Add multi-horizon probabilities, calibration, portable model artifacts and explanations.
5. Replay held-out forecasts in a next-session historical simulator.
6. Add timestamped, company-aware news processing with a labeled smoke dataset.
7. Track promotions, realized outcomes and drift.
8. Publish bounded FastAPI endpoints and the research dashboard.
9. Ground a quota-limited research assistant in stored observations.
10. Run tests, document results and package the free deployment.

## Phase results

| Phase | Delivered evidence |
| --- | --- |
| 1 · Audit | Raw CSV quality report and source audit. Legacy root, health and symbol routes returned HTTP 200 in a local smoke test. Legacy model performance remains unverified. |
| 2 · ETL and storage | Instrument catalog, transactional upserts, provider retry, versioned private PostgreSQL schema and operational records. The demo catalog produced 1,255 validated sessions for each synthetic instrument. |
| 3 · Point-in-time research | Regression tests exercise future price changes, grouped dates, overlapping label intervals, holiday calendars and missing observations. |
| 4 · Prediction and evaluation | Full model comparison completed on synthetic and archive datasets. The portable archive candidates scored 41.39% to 43.14% accuracy. The 20-session candidate lost to the prior baseline on holdout log loss. |
| 5 · Replay | Twelve synthetic instrument/horizon simulations using fixed assumptions. Regression tests verify next-open execution and that earlier equity is independent of future price changes. |
| 6 · News | Lexicon and entity evaluation on ten hand-labeled synthetic headlines. Seven of eight sentiment labels and ten of ten entity assignments matched. |
| 7 · Lifecycle | Registry, promotion and rollback, batch forecasts, maturity reconciliation, feature and probability drift, and operational retention. |
| 8 · Workspace | Swagger and nine browser-tested React views. Headless testing used the production bundle with requests handled by the real FastAPI test client. |
| 9 · Research assistant | Deterministic source extraction, fixed free routing, and transactional account and global quotas. Verified with mocked router responses. |
| 10 · Packaging | PostgreSQL integration, CI workflows, Docker and free service configuration, two benchmark reports, screenshots, and portfolio and interview material. Cloud accounts and live provider checks remain unconfigured. |

The v2 deployment uses the portable model path. Existing SQLite accounts and executable model bundles stay in the legacy workflow. Historical archive adjustment and revision histories are incomplete. News and benchmark data are available for research, with price-only inputs in promoted forecast candidates until there is enough point-in-time data to evaluate additional features.

The final Pytest run passed 16 tests, including PostgreSQL 17 migrations, idempotent loading, full demo seeding and API reads on PostgreSQL. Two credentialed live tests were skipped. Python lint and scoped type checks, frontend lint and production build, and desktop and mobile browser checks passed. The Compose, Render and GitHub Actions files parsed successfully. Docker image execution and cloud deployment were outside the local verification environment.

## Free deployment checks

- Cloudflare Pages Free lists 500 builds per month and one concurrent build. [Pages limits](https://developers.cloudflare.com/pages/platform/limits/)
- Render Free allocates 750 instance hours per workspace per month. Local service files are ephemeral. Keep billing disabled or enforce a zero spend limit. [Render free services](https://render.com/docs/free)
- Supabase Free lists a 500 MB database quota and can pause after a week of inactivity. [Supabase pricing](https://supabase.com/pricing)
- OpenRouter documents zero token pricing for `openrouter/free`; free request limits depend on the account. [Free router](https://openrouter.ai/openrouter/free/) · [OpenRouter limits](https://openrouter.ai/docs/faq)
- Standard GitHub-hosted Actions runners are free for public repositories. Private repositories must use included minutes with paid spending disabled. [GitHub Actions billing](https://docs.github.com/en/actions/concepts/billing-and-usage)
