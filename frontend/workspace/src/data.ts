import { createClient } from "@supabase/supabase-js";
import { useEffect, useState } from "react";

const origin = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");
const authUrl = import.meta.env.VITE_SUPABASE_URL;
const authKey = import.meta.env.VITE_SUPABASE_PUBLISHABLE_KEY;
export const auth = authUrl && authKey ? createClient(authUrl, authKey, { auth: { persistSession: false } }) : null;

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(origin + "/api/v2" + path, init);
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new Error(typeof error?.detail === "string" ? error.detail : "The data service is unavailable. Try again shortly.");
  }
  return response.json() as Promise<T>;
}

export function useData<T>(path: string | null, refresh = 0, token?: string) {
  const key = path === null ? null : JSON.stringify([path, refresh, token]);
  const [result, setResult] = useState<{ key: string; data: T | null; error: string | null } | null>(null);
  useEffect(() => {
    if (!path || !key) return;
    const controller = new AbortController();
    request<T>(path, {
      signal: controller.signal,
      headers: token ? { Authorization: "Bearer " + token } : undefined,
    }).then(
      (data) => setResult({ key, data, error: null }),
      (error: Error) => {
        if (!controller.signal.aborted) setResult({ key, data: null, error: error.message });
      },
    );
    return () => controller.abort();
  }, [path, key, token]);
  return result?.key === key ? result : { data: null, error: null };
}

export type Items<T> = { items: T[] };
export type Instrument = {
  id: string; name: string; exchange: string; kind: string; currency: string;
  session_date: string | null; close: number | null; volume: number | null; source: string | null;
  close_at: string | null; acquired_at: string | null; price_change: number | null; freshness: string;
};
export type Bar = {
  session_date: string; open: number; high: number; low: number; close: number; volume: number;
};
export type Term = { feature: string; logit_contribution: number };
export type Direction = "UP" | "NEUTRAL" | "DOWN";
export type Forecast = {
  horizon: number; model_version: string; feature_version: string; forecast_at: string;
  target_session: string; session_date: string; threshold: number; up: number; neutral: number; down: number;
  registry_status: string; maximum_probability: number; normalized_entropy: number; realized_label: number | null;
  realized_return: number | null; explanation: { predicted_class: Direction; by_class: Record<Direction, Term[]> };
};
export type News = {
  id: string; headline: string; publisher: string; url: string; event: string;
  published_at: string; acquired_at: string; relevance: number; sentiment: number; importance: number;
};
export type Sentiment = {
  as_of: string; momentum_7_vs_30: number | null;
  windows: Record<string, { article_count: number; mean_sentiment: number | null; positive_ratio: number | null; negative_ratio: number | null }>;
};
export type Measures = {
  count: number; accuracy: number; balanced_accuracy: number; macro_f1: number; log_loss: number;
  multiclass_brier: number; roc_auc_ovr: number | null; confusion_matrix: number[][];
  reliability: Record<Direction, { mean_probability: number; fraction_positive: number; count: number }[]>;
};
export type Period = { start: string; end: string; last_label: string; rows: number };
export type Model = {
  version: string; feature_version: string; model: string; created_at: string; horizon: number; eligible: boolean;
  champion: string | null; importance: Record<string, number>; test: Measures; periods: Record<string, Period>;
  report?: { by_instrument: Record<string, Measures>; by_quarter: Record<string, Measures>; by_regime: Record<string, Measures>;
    test_comparison: Record<string, Measures>; walk_forward_mean_log_loss: Record<string, number> };
};
export type Backtest = {
  id: string; horizon: number; model_version: string;
  simulation: {
    coverage: { start: string; end: string; sessions: number; signal_count: number };
    metrics: Record<string, number | null>; benchmark_instrument: string;
    equity: { session: string; equity: number; benchmark: number; drawdown: number }[];
    assumptions: Record<string, number>; limitations: string[];
    transactions: { session: string; side: string; shares: number; price: number; fee: number; pnl?: number }[];
  };
};
export type Monitor = {
  as_of: string; drift_threshold: number; recent_failed_ingestion: number; recent_failed_inference: number;
  champions: { horizon: number; version: string; created_at: string }[];
  pipeline_runs: { id: string; started_at: string; source: string; status: string;
    quality: { accepted: number; missing_sessions: number; completeness: number | null } | null }[];
  inference_runs: { started_at: string; status: string; missing_rate: number | null; predictions_written: number }[];
  forecasts_by_model: Record<string, { recent_forecasts: number; matured: number; realized: Partial<Measures>;
    feature_psi: Record<string, number> | null; prediction_psi: number | null; retraining_eligible: boolean }>;
};
export type Indicators = {
  version: string; definitions: Record<string, string>; values: Record<string, number | null>; session: string | null;
  comparison: { benchmark: string; start: string; end: string; instrument_return: number; benchmark_return: number } | null;
};
export type Watch = { id: string; name: string; kind: string; created_at: string };
export type Research = {
  interpretation: string; generated_at: string; model: string;
  measured_context: { id: string; timestamp: string; publisher?: string; source?: string; url?: string; headline?: string }[];
};
