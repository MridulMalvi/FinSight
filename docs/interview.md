# Portfolio and interview preparation

## Resume bullets

- Built a FastAPI market and news ETL with exchange calendars, idempotent SQL upserts, source provenance and data-quality reporting. Audited 47,087 archived OHLCV rows and identified 269 invalid bars.
- Implemented four session-based classification horizons and a purged walk-forward evaluation pipeline that compares logistic regression, Random Forest, XGBoost, LightGBM, a soft-voting ensemble and two benchmarks.
- Evaluated calibrated classifiers on three archived NSE instruments. The 1-session holdout contained 1,275 forecasts and recorded 1.075 log loss against 1.087 for the majority prior.
- Developed next-open historical simulation with fees, slippage and mark-to-market equity, plus versioned forecasts, logit contributions and horizon maturity checks.
- Built a nine-view React and TypeScript research workspace backed by FastAPI, with Supabase token validation, owner-scoped watchlists and a quota-tested, free-only OpenRouter integration.

## Interview questions

1. How does the label end date determine whether a training row must be purged before a fold?
2. Why can a date-sorted multi-ticker dataset leak when split by row count?
3. What happens to a 5-session label when the third exchange session has no observed price?
4. Why is a close with a known split different from a retrospectively adjusted close for reproducible inference?
5. How do you distinguish statistical calibration, decision thresholds and class-weighted training?
6. Why might a low-log-loss model have modest macro F1? What did you observe in the archive results?
7. How does the project handle a repeat provider response or two conflicting prices for the same session?
8. How would you version a corrected historical price and prove which values produced an earlier forecast?
9. How do the local logit terms relate to the final three probabilities?
10. How are fees, slippage, position limits and order time represented in the backtest?
11. What is the difference between a feature PSI alert and evidence of realized model degradation?
12. How do the PostgreSQL schema, Supabase token verification and owner-scoped SQL work together?
13. How do you make an LLM request reproducible and budget-bounded when the routing provider can be unavailable?
14. What would you need to validate a useful news signal beyond the labeled smoke set?
