CREATE TABLE users (
    id TEXT PRIMARY KEY, role TEXT NOT NULL DEFAULT 'researcher'
        CHECK (role IN ('researcher', 'admin')), created_at TEXT NOT NULL
);
CREATE TABLE instruments (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, exchange TEXT NOT NULL, calendar TEXT NOT NULL,
    timezone TEXT NOT NULL, currency TEXT NOT NULL, kind TEXT NOT NULL, provider_symbol TEXT,
    active BOOLEAN NOT NULL DEFAULT TRUE
);
CREATE TABLE market_prices (
    instrument_id TEXT NOT NULL REFERENCES instruments(id), session_date TEXT NOT NULL,
    open DOUBLE PRECISION NOT NULL CHECK (open > 0), high DOUBLE PRECISION NOT NULL,
    low DOUBLE PRECISION NOT NULL CHECK (low > 0), close DOUBLE PRECISION NOT NULL CHECK (close > 0),
    volume BIGINT NOT NULL CHECK (volume >= 0), adj_close DOUBLE PRECISION,
    dividend DOUBLE PRECISION, split DOUBLE PRECISION,
    close_at TEXT NOT NULL, source TEXT NOT NULL, acquired_at TEXT NOT NULL, processing_version TEXT NOT NULL,
    CHECK (high >= open AND high >= close AND low <= open AND low <= close),
    PRIMARY KEY (instrument_id, session_date)
);
CREATE TABLE financial_news (
    id TEXT PRIMARY KEY, headline TEXT NOT NULL, summary TEXT NOT NULL,
    publisher TEXT NOT NULL, url TEXT NOT NULL, published_at TEXT NOT NULL,
    acquired_at TEXT NOT NULL, source TEXT NOT NULL
);
CREATE INDEX news_available ON financial_news (published_at, acquired_at);
CREATE TABLE news_sentiment (
    news_id TEXT NOT NULL REFERENCES financial_news(id) ON DELETE CASCADE,
    instrument_id TEXT NOT NULL REFERENCES instruments(id), version TEXT NOT NULL,
    sentiment DOUBLE PRECISION NOT NULL CHECK (sentiment BETWEEN -1 AND 1),
    relevance DOUBLE PRECISION NOT NULL CHECK (relevance BETWEEN 0 AND 1),
    importance DOUBLE PRECISION NOT NULL, event TEXT NOT NULL,
    PRIMARY KEY (news_id, instrument_id, version)
);
CREATE INDEX news_by_instrument ON news_sentiment (instrument_id, version);
CREATE TABLE technical_features (
    instrument_id TEXT NOT NULL, session_date TEXT NOT NULL, version TEXT NOT NULL,
    available_at TEXT NOT NULL, feature_values TEXT NOT NULL,
    PRIMARY KEY (instrument_id, session_date, version),
    FOREIGN KEY (instrument_id, session_date) REFERENCES market_prices(instrument_id, session_date) ON DELETE CASCADE
);
CREATE TABLE training_runs (
    id TEXT PRIMARY KEY, started_at TEXT NOT NULL, dataset_version TEXT NOT NULL,
    config TEXT NOT NULL, periods TEXT NOT NULL
);
CREATE TABLE model_registry (
    version TEXT PRIMARY KEY, training_run_id TEXT NOT NULL REFERENCES training_runs(id),
    horizon INTEGER NOT NULL CHECK (horizon IN (1, 5, 10, 20)),
    feature_version TEXT NOT NULL, created_at TEXT NOT NULL, artifact TEXT NOT NULL,
    eligible BOOLEAN NOT NULL
);
CREATE TABLE champions (
    horizon INTEGER PRIMARY KEY, version TEXT NOT NULL REFERENCES model_registry(version)
);
CREATE TABLE model_promotions (
    id TEXT PRIMARY KEY, horizon INTEGER NOT NULL, version TEXT NOT NULL REFERENCES model_registry(version),
    previous_version TEXT REFERENCES model_registry(version), promoted_at TEXT NOT NULL
);
CREATE INDEX promotions_by_horizon ON model_promotions (horizon, promoted_at);
CREATE TABLE predictions (
    instrument_id TEXT NOT NULL REFERENCES instruments(id), session_date TEXT NOT NULL,
    model_version TEXT NOT NULL REFERENCES model_registry(version), forecast_at TEXT NOT NULL,
    target_session TEXT NOT NULL, target_close_at TEXT NOT NULL, reference_close DOUBLE PRECISION NOT NULL,
    threshold DOUBLE PRECISION NOT NULL, down DOUBLE PRECISION NOT NULL CHECK (down BETWEEN 0 AND 1),
    neutral DOUBLE PRECISION NOT NULL CHECK (neutral BETWEEN 0 AND 1),
    up DOUBLE PRECISION NOT NULL CHECK (up BETWEEN 0 AND 1), feature_values TEXT NOT NULL,
    contributions TEXT NOT NULL, PRIMARY KEY (instrument_id, session_date, model_version),
    CHECK (ABS(down + neutral + up - 1.0) < 0.000001)
);
CREATE INDEX predictions_maturity ON predictions (target_close_at);
CREATE TABLE realized_outcomes (
    instrument_id TEXT NOT NULL, session_date TEXT NOT NULL, model_version TEXT NOT NULL,
    evaluated_at TEXT NOT NULL, realized_return DOUBLE PRECISION NOT NULL,
    label INTEGER NOT NULL CHECK (label BETWEEN 0 AND 2),
    PRIMARY KEY (instrument_id, session_date, model_version),
    FOREIGN KEY (instrument_id, session_date, model_version)
        REFERENCES predictions(instrument_id, session_date, model_version) ON DELETE CASCADE
);
CREATE TABLE backtest_runs (
    id TEXT PRIMARY KEY, model_version TEXT NOT NULL REFERENCES model_registry(version),
    instrument_id TEXT NOT NULL REFERENCES instruments(id), created_at TEXT NOT NULL, result TEXT NOT NULL
);
CREATE INDEX backtest_by_instrument ON backtest_runs (instrument_id, created_at);
CREATE TABLE evaluation_metrics (
    model_version TEXT NOT NULL REFERENCES model_registry(version), scope TEXT NOT NULL, metrics TEXT NOT NULL,
    PRIMARY KEY (model_version, scope)
);
CREATE TABLE pipeline_runs (
    id TEXT PRIMARY KEY, instrument_id TEXT NOT NULL REFERENCES instruments(id), source TEXT NOT NULL,
    started_at TEXT NOT NULL, finished_at TEXT, status TEXT NOT NULL CHECK (status IN ('running', 'success', 'failed')),
    watermark TEXT, error TEXT
);
CREATE INDEX pipeline_watermarks ON pipeline_runs (instrument_id, source, status, finished_at);
CREATE TABLE data_quality_reports (
    run_id TEXT PRIMARY KEY REFERENCES pipeline_runs(id) ON DELETE CASCADE, report TEXT NOT NULL
);
CREATE TABLE watchlists (
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE, instrument_id TEXT NOT NULL REFERENCES instruments(id),
    created_at TEXT NOT NULL, PRIMARY KEY (user_id, instrument_id)
);
CREATE TABLE alerts (
    id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    instrument_id TEXT REFERENCES instruments(id), created_at TEXT NOT NULL, message TEXT NOT NULL,
    acknowledged BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE TABLE user_feedback (
    id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL, message TEXT NOT NULL
);
CREATE TABLE api_quotas (
    bucket TEXT NOT NULL, subject TEXT NOT NULL, period TEXT NOT NULL, count INTEGER NOT NULL,
    PRIMARY KEY (bucket, subject, period)
);
