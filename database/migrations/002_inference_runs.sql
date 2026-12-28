CREATE TABLE inference_runs (
    id TEXT PRIMARY KEY, instrument_id TEXT NOT NULL REFERENCES instruments(id),
    started_at TEXT NOT NULL, finished_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('success', 'skipped', 'failed')),
    missing_rate DOUBLE PRECISION, predictions_written INTEGER NOT NULL, error TEXT
);
CREATE INDEX inference_recent ON inference_runs (finished_at);
