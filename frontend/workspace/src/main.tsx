import { StrictMode, useEffect, useState, type FormEvent, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity, ArrowDownRight, ArrowRight, ArrowUpRight, BarChart3, Bell, BookOpen, CandlestickChart,
  ChevronDown, CircleHelp, Clock3, FlaskConical, Layers3, LayoutDashboard, LogIn, Menu, Newspaper,
  Radar, Sparkles, Star, X,
} from "lucide-react";
import { Chart, Reliability } from "./charts";
import {
  auth, request, useData,
  type Backtest, type Direction, type Forecast, type Indicators, type Instrument, type Items,
  type Measures, type Model, type Monitor, type News, type Research, type Sentiment, type Watch, type Bar,
} from "./data";
import "./styles.css";

const pages = [
  { id: "overview", name: "Market overview", icon: LayoutDashboard },
  { id: "analytics", name: "Instrument analytics", icon: CandlestickChart },
  { id: "predictions", name: "Prediction centre", icon: Sparkles },
  { id: "news", name: "News intelligence", icon: Newspaper },
  { id: "backtests", name: "Historical backtesting", icon: FlaskConical },
  { id: "evaluation", name: "Model evaluation", icon: BarChart3 },
  { id: "monitor", name: "MLOps monitoring", icon: Radar },
  { id: "watchlist", name: "Watchlist", icon: Star },
  { id: "assistant", name: "Research assistant", icon: BookOpen },
] as const;
type Page = typeof pages[number]["id"];
const directions = ["UP", "NEUTRAL", "DOWN"] as const;
const number = (value?: number | null, digits = 2) => value == null ? "—" : new Intl.NumberFormat("en", {
  minimumFractionDigits: digits, maximumFractionDigits: digits,
}).format(value);
const pct = (value?: number | null, digits = 2) => value == null ? "—" : number(value * 100, digits) + "%";
const displayDate = (date?: string | null) => date ? new Intl.DateTimeFormat("en", {
  month: "short", day: "numeric", year: "numeric", timeZone: "UTC",
}).format(new Date(date)) : "—";
const short = (id: string) => id.split(":").at(-1);
const label = (text: string) => text.replaceAll("_", " ");
const position = (value?: number | null) => value == null ? "" : value >= 0 ? "positive" : "negative";
const pageFromHash = () => pages.find((item) => "#" + item.id === window.location.hash)?.id ?? "overview";
const authHeader = (token: string) => ({ "Content-Type": "application/json", Authorization: "Bearer " + token });

function Card({ title, aside, children, className = "" }: { title?: ReactNode; aside?: ReactNode; children: ReactNode; className?: string }) {
  return <section className={`card ${className}`}>
    {title && <div className="card-heading"><h2>{title}</h2>{aside}</div>}
    {children}
  </section>;
}

function Status({ error, empty, loading }: { error?: string | null; empty?: string; loading?: boolean }) {
  if (error) return <div className="status error" role="alert">{error}</div>;
  return <div className="status" role="status">{loading ? "Loading research data…" : empty ?? "No observations available."}</div>;
}

function Table({ headers, rows }: { headers: string[]; rows: ReactNode[][] }) {
  return <div className="table-wrap"><table><thead><tr>{headers.map((header) => <th scope="col" key={header}>{header}</th>)}</tr></thead>
    <tbody>{rows.map((row, index) => <tr key={index}>{row.map((cell, column) => <td key={column}>{cell}</td>)}</tr>)}</tbody>
  </table></div>;
}

function Stat({ name, value, note }: { name: string; value: ReactNode; note?: ReactNode }) {
  return <div className="stat"><span>{name}</span><strong>{value}</strong>{note && <small>{note}</small>}</div>;
}

function PricePanel({ instrument }: { instrument: Instrument }) {
  const [range, setRange] = useState(90);
  const result = useData<Items<Bar>>(`/market/${instrument.id}?limit=${range}`);
  return <Card className="price-card" title={<><span className="instrument-mark"><Activity size={18} /></span>
    <span>{instrument.name}<small>{short(instrument.id)} · {instrument.currency}</small></span></>}
    aside={<div className="segmented" aria-label="Chart range">
      {[[30, "1M"], [90, "4M"], [260, "1Y"]].map(([value, name]) =>
        <button key={value} aria-pressed={range === value} onClick={() => setRange(Number(value))}>{name}</button>)}
    </div>}>
    <div className="price-summary"><strong>{number(instrument.close)}</strong>
      <span className={position(instrument.price_change)}>{instrument.price_change == null ? null
        : instrument.price_change >= 0 ? <ArrowUpRight size={15} /> : <ArrowDownRight size={15} />}{pct(instrument.price_change)}</span>
      <small><Clock3 size={13} /> {displayDate(instrument.session_date)}</small>
    </div>
    {result.data?.items.length ? <Chart bars={result.data.items} label={`${instrument.name} historical candlesticks`} />
      : <Status error={result.error} loading={!result.data} />}
  </Card>;
}

function NewsList({ items }: { items: News[] }) {
  if (!items.length) return <Status empty="No company-matched headlines are available." />;
  return <div className="headlines">{items.map((item) => <article key={item.id}>
    <div><div className="headline-meta"><span>{item.publisher}</span><span>{displayDate(item.published_at)}</span></div>
      {item.url ? <a href={item.url} target="_blank" rel="noreferrer">{item.headline} <ArrowUpRight size={14} /></a> : <strong>{item.headline}</strong>}
    </div><span className={"badge " + (item.sentiment > 0.1 ? "positive" : item.sentiment < -0.1 ? "negative" : "neutral")}>
      {item.sentiment > 0.1 ? "Positive" : item.sentiment < -0.1 ? "Negative" : "Neutral"}
    </span>
  </article>)}</div>;
}

function Probabilities({ forecast }: { forecast: Forecast }) {
  return <div className="probability">
    <div className="probability-track" aria-label={directions.map((direction) => direction + " " + pct(prob(forecast, direction), 1)).join(", ")}>
      {directions.map((direction) => <span key={direction} className={direction.toLowerCase()}
        style={{ width: pct(prob(forecast, direction), 3) }} />)}
    </div>
    <div className="probability-labels">{directions.map((direction) => <span key={direction}>
      <i className={direction.toLowerCase()} />{direction} <strong>{pct(prob(forecast, direction), 1)}</strong>
    </span>)}</div>
  </div>;
}
const prob = (forecast: Forecast, direction: Direction) => direction === "UP" ? forecast.up : direction === "DOWN" ? forecast.down : forecast.neutral;

function Overview({ instrument, items, select, navigate }: {
  instrument: Instrument; items: Instrument[]; select: (id: string) => void; navigate: (page: Page) => void;
}) {
  const news = useData<Items<News>>("/news/" + instrument.id + "?limit=3");
  const forecasts = useData<Items<Forecast>>("/predictions/" + instrument.id + "?limit=4");
  return <>
    <section className="market-strip" aria-label="Market instruments">
      {items.filter((item) => item.close != null).slice(0, 4).map((item) => <button
        className={item.id === instrument.id ? "ticker active" : "ticker"} key={item.id} onClick={() => select(item.id)}>
        <div><span className="ticker-symbol">{short(item.id)}</span><span className="tag">{item.kind}</span></div>
        <div><strong>{number(item.close)}</strong><span className={position(item.price_change)}>{pct(item.price_change)}</span></div>
        <small>{item.name}</small>
      </button>)}
    </section>
    <div className="workspace-grid">
      <PricePanel instrument={instrument} />
      <Card title="Forecast snapshot" aside={<button className="text-button" onClick={() => navigate("predictions")}>View forecasts <ArrowRight size={14} /></button>}>
        {forecasts.data?.items.length ? <div className="snapshot">{forecasts.data.items.map((forecast) =>
          <div key={forecast.model_version}><div className="snapshot-label"><strong>{forecast.horizon} session{forecast.horizon > 1 ? "s" : ""}</strong>
            <span>{displayDate(forecast.target_session)}</span></div><Probabilities forecast={forecast} /></div>)}</div>
          : <Status error={forecasts.error} loading={!forecasts.data} empty="No forecasts have been generated for this instrument." />}
      </Card>
      <Card title="Latest company news" aside={<button className="text-button" onClick={() => navigate("news")}>All headlines <ArrowRight size={14} /></button>}>
        {news.data ? <NewsList items={news.data.items} /> : <Status error={news.error} loading />}
      </Card>
      <Card title="Data status"><div className="stats stacked">
        <Stat name="Latest completed session" value={displayDate(instrument.session_date)} />
        <Stat name="Session volume" value={number(instrument.volume, 0)} />
        <Stat name="Price source" value={instrument.source ? label(instrument.source) : "—"} note={instrument.freshness} />
      </div></Card>
    </div>
  </>;
}

function Analytics({ instrument }: { instrument: Instrument }) {
  const result = useData<Indicators>("/indicators/" + instrument.id);
  const sentiment = useData<Sentiment>("/sentiment/" + instrument.id);
  return <div className="workspace-grid"><PricePanel instrument={instrument} />
    <Card title="Benchmark comparison">{result.data?.comparison ? <div className="stats stacked">
      <Stat name={instrument.name} value={pct(result.data.comparison.instrument_return)} />
      <Stat name={short(result.data.comparison.benchmark) || "Benchmark"} value={pct(result.data.comparison.benchmark_return)} />
      <small>{displayDate(result.data.comparison.start)} to {displayDate(result.data.comparison.end)}</small>
    </div> : <Status error={result.error} loading={!result.data} empty="Matched benchmark history is unavailable." />}</Card>
    <Card title="Technical indicators" aside={<span className="muted">{displayDate(result.data?.session)}</span>}>
      {result.data && Object.keys(result.data.values).length ? <Table headers={["Indicator", "Value", "Definition"]}
        rows={Object.entries(result.data.values).map(([name, value]) => [label(name), number(value, 4), result.data?.definitions[name]])} />
        : <Status error={result.error} loading={!result.data} />}
    </Card>
    <Card title="Sentiment across time windows">
      {sentiment.data ? <SentimentTable data={sentiment.data} /> : <Status error={sentiment.error} loading />}
    </Card>
  </div>;
}

function Predictions({ instrument }: { instrument: Instrument }) {
  const result = useData<Items<Forecast>>("/predictions/" + instrument.id + "?history=true");
  const [horizon, setHorizon] = useState(1);
  const forecasts = result.data?.items ?? [];
  const latest = forecasts.filter((entry, index, all) => index === all.findIndex((item) => item.horizon === entry.horizon));
  const selected = latest.find((entry) => entry.horizon === horizon) ?? latest[0];
  if (!selected) return <Card><Status loading={!result.data} error={result.error} empty="No forecast history is available." /></Card>;
  const terms = selected.explanation.by_class[selected.explanation.predicted_class];
  return <div className="workspace-grid">
    <Card title={`${selected.horizon}-session forecast`} aside={<div className="segmented" aria-label="Forecast horizon">
      {latest.map((item) => <button aria-pressed={selected.horizon === item.horizon} onClick={() => setHorizon(item.horizon)} key={item.horizon}>{item.horizon}D</button>)}
    </div>}>
      <div className="forecast-summary"><span className={"badge " + selected.explanation.predicted_class.toLowerCase()}>{selected.explanation.predicted_class}</span>
        <p>{selected.registry_status} · issued {displayDate(selected.forecast_at)} · target {displayDate(selected.target_session)}</p></div>
      <Probabilities forecast={selected} />
      <div className="stats"><Stat name="Maximum probability" value={pct(selected.maximum_probability, 1)} />
        <Stat name="Normalized entropy" value={number(selected.normalized_entropy, 3)} />
        <Stat name="Direction threshold" value={`±${pct(selected.threshold)}`} /></div>
      <small className="muted">Model {selected.model_version} · {selected.feature_version}</small>
    </Card>
    <Card title="Local feature contributions">
      <div className="contribution-list">{terms.map((term) => <div key={term.feature}><span>{label(term.feature)}</span>
        <meter min={0} max={Math.max(...terms.map((item) => Math.abs(item.logit_contribution)), 0.001)} value={Math.abs(term.logit_contribution)}
          aria-label={term.feature} /><strong className={position(term.logit_contribution)}>{number(term.logit_contribution, 3)}</strong></div>)}</div>
      <p className="footnote">Calibrated class logit terms describe model associations.</p>
    </Card>
    <Card className="full" title="Forecast history">
      <Table headers={["Issued", "Horizon", "Target", "Model", "UP", "NEUTRAL", "DOWN", "Realized"]}
        rows={forecasts.map((item) => [displayDate(item.forecast_at), `${item.horizon}D`, displayDate(item.target_session),
          item.model_version, pct(item.up, 1), pct(item.neutral, 1), pct(item.down, 1),
          item.realized_label == null ? "Pending / unavailable" : `${["DOWN", "NEUTRAL", "UP"][item.realized_label]} · ${pct(item.realized_return)}`])} />
    </Card>
  </div>;
}

function SentimentTable({ data }: { data: Sentiment }) {
  return <><Table headers={["Window", "Articles", "Mean", "Positive / negative"]}
    rows={Object.entries(data.windows).map(([days, row]) => [days + " days", row.article_count, number(row.mean_sentiment),
      `${pct(row.positive_ratio, 0)} / ${pct(row.negative_ratio, 0)}`])} />
    <p className="footnote">7-day vs 30-day momentum {number(data.momentum_7_vs_30, 3)} · as of {displayDate(data.as_of)}</p></>;
}

function NewsPage({ instrument }: { instrument: Instrument }) {
  const [offset, setOffset] = useState(0);
  const news = useData<Items<News> & { next_offset: number | null; as_of: string }>(`/news/${instrument.id}?limit=15&offset=${offset}`);
  const sentiment = useData<Sentiment>("/sentiment/" + instrument.id);
  return <div className="workspace-grid">
    <Card title="Company headlines" aside={<div className="segmented"><button disabled={!offset} onClick={() => setOffset(offset - 15)}>Previous</button>
      <button disabled={!news.data?.next_offset} onClick={() => setOffset(offset + 15)}>Next</button></div>}>
      {news.data ? <><NewsList items={news.data.items} />
        {news.data.items.length > 0 && <Table headers={["Published (UTC)", "Event", "Relevance", "Importance"]}
          rows={news.data.items.map((item) => [item.published_at.replace("T", " ").slice(0, 16), label(item.event), pct(item.relevance, 0), number(item.importance)])} />}</>
        : <Status error={news.error} loading />}
    </Card>
    <Card title="Sentiment windows">{sentiment.data ? <SentimentTable data={sentiment.data} />
      : <Status error={sentiment.error} loading />}</Card>
  </div>;
}

function Backtests({ instrument }: { instrument: Instrument }) {
  const result = useData<Items<Backtest>>("/backtests/" + instrument.id);
  const [selected, setSelected] = useState("");
  const current = result.data?.items.find((item) => item.id === selected) ?? result.data?.items[0];
  if (!current) return <Card><Status error={result.error} loading={!result.data} empty="No saved simulations are available for this instrument." /></Card>;
  const simulation = current.simulation;
  const series = [
    { name: "Portfolio", color: "#42d9b7", data: simulation.equity.map((item) => ({ time: item.session, value: item.equity })) },
    { name: "Benchmark", color: "#7196f8", data: simulation.equity.map((item) => ({ time: item.session, value: item.benchmark })) },
  ];
  return <div className="workspace-grid"><Card title="Simulated portfolio" aside={<select aria-label="Backtest" value={current.id} onChange={(e) => setSelected(e.target.value)}>
    {result.data?.items.map((item) => <option key={item.id} value={item.id}>{item.horizon}D · {item.id.slice(0, 7)}</option>)}
  </select>}>
    <div className="stats"><Stat name="Cumulative return" value={pct(simulation.metrics.cumulative_return)} />
      <Stat name="Benchmark return" value={pct(simulation.metrics.benchmark_return)} />
      <Stat name="Max drawdown" value={pct(simulation.metrics.max_drawdown)} /></div>
    <Chart series={series} label="Simulated equity in teal and benchmark in blue" />
    <p className="footnote"><span className="positive">Portfolio</span> · <span className="blue">Benchmark {simulation.benchmark_instrument}</span>
      {" · "}{displayDate(simulation.coverage.start)} to {displayDate(simulation.coverage.end)}</p>
  </Card>
  <Card title="Simulation assumptions"><div className="stats stacked">
    <Stat name="Sharpe ratio" value={number(simulation.metrics.sharpe)} />
    <Stat name="Closed trades" value={number(simulation.metrics.closed_trades, 0)} note={`Win rate ${pct(simulation.metrics.win_rate, 1)}`} />
    <Stat name="Fees and slippage" value={number(simulation.metrics.costs)} />
  </div><dl className="definitions">{Object.entries(simulation.assumptions).map(([name, value]) =>
    <div key={name}><dt>{label(name)}</dt><dd>{number(value, 3)}</dd></div>)}</dl>
    <ul className="footnote">{simulation.limitations.map((item) => <li key={item}>{item}</li>)}</ul>
  </Card>
  <Card title="Portfolio drawdown"><Chart label="Simulated drawdown over time"
    series={[{ name: "Drawdown (%)", color: "#f47e8c", data: simulation.equity.map((item) => ({ time: item.session, value: item.drawdown * 100 })) }]} /></Card>
  <Card title="Transactions">{simulation.transactions.length ? <Table headers={["Session", "Side", "Shares", "Price", "Fee"]}
    rows={simulation.transactions.map((item) => [item.session, item.side, item.shares, number(item.price), number(item.fee)])} />
    : <Status empty="The configured rule did not execute any orders." />}</Card></div>;
}

const scoreRows = (entries: [string, Measures][]) => entries.map(([name, score]) =>
  [label(name), score.count, pct(score.accuracy, 1), pct(score.balanced_accuracy, 1), number(score.macro_f1, 3), number(score.log_loss, 3)]);

function Evaluation() {
  const models = useData<Items<Model>>("/evaluation");
  const [selected, setSelected] = useState("");
  const [direction, setDirection] = useState<Direction>("UP");
  const model = models.data?.items.find((item) => item.version === selected) ?? models.data?.items[0];
  const detail = useData<Items<Model>>(model ? "/evaluation?version=" + model.version : null);
  const report = detail.data?.items[0]?.report;
  if (!model) return <Card><Status error={models.error} loading={!models.data} empty="No evaluation reports are available." /></Card>;
  return <div className="workspace-grid">
    <Card title="Held-out classification" aside={<select aria-label="Evaluation model" value={model.version} onChange={(e) => setSelected(e.target.value)}>
      {models.data?.items.map((item) => <option key={item.version} value={item.version}>{item.horizon}D · {item.version.slice(0, 7)}</option>)}
    </select>}>
      <div className="stats"><Stat name="Accuracy" value={pct(model.test.accuracy, 1)} /><Stat name="Balanced accuracy" value={pct(model.test.balanced_accuracy, 1)} />
        <Stat name="Macro F1" value={number(model.test.macro_f1, 3)} /><Stat name="Log loss" value={number(model.test.log_loss, 3)} />
        <Stat name="Brier score" value={number(model.test.multiclass_brier, 3)} /><Stat name="ROC-AUC" value={number(model.test.roc_auc_ovr, 3)} /></div>
      <Table headers={["Window", "Start", "End", "Last target", "Rows"]} rows={Object.entries(model.periods).map(([name, period]) =>
        [name, period.start, period.end, period.last_label, period.rows])} />
    </Card>
    <Card title="Probability reliability" aside={<select aria-label="Reliability class" value={direction} onChange={(e) => setDirection(e.target.value as Direction)}>
      {directions.map((key) => <option key={key}>{key}</option>)}
    </select>}>
      <Reliability points={model.test.reliability[direction] ?? []} />
      <p className="footnote">Predicted probability (horizontal) vs observed frequency (vertical)</p>
    </Card>
    <Card title="Global feature importance"><div className="contribution-list">
      {Object.entries(model.importance).sort((a, b) => b[1] - a[1]).slice(0, 10).map(([name, value]) =>
        <div key={name}><span>{label(name)}</span><meter min={0} max={Math.max(...Object.values(model.importance), 0.001)} value={value}
          aria-label={name} /><strong>{number(value, 3)}</strong></div>)}</div></Card>
    <Card title="Confusion matrix"><Table headers={["Actual ↓ / Predicted →", "DOWN", "NEUTRAL", "UP"]}
      rows={model.test.confusion_matrix.map((row, idx) => [["DOWN", "NEUTRAL", "UP"][idx], ...row])} /></Card>
    {report && Object.entries({ "Model comparison": report.test_comparison, "By instrument": report.by_instrument,
      "By quarter": report.by_quarter, "By volatility regime": report.by_regime }).map(([title, group]) =>
      <Card key={title} title={title}><Table headers={["Group", "Rows", "Accuracy", "Balanced", "Macro F1", "Log loss"]}
        rows={scoreRows(Object.entries(group))} /></Card>)}
    {detail.error && <Status error={detail.error} />}
  </div>;
}

function Monitoring({ instrument }: { instrument: Instrument }) {
  const result = useData<Monitor>("/monitoring/" + instrument.id);
  if (!result.data) return <Card><Status error={result.error} loading /></Card>;
  const data = result.data;
  return <div className="workspace-grid"><Card title="Pipeline health"><div className="stats">
    <Stat name="Failed ingestion jobs" value={data.recent_failed_ingestion} /><Stat name="Failed inference jobs" value={data.recent_failed_inference} />
    <Stat name="Freshness" value={instrument.freshness} note={displayDate(instrument.session_date)} />
  </div>{data.pipeline_runs.length ? <Table headers={["Started", "Source", "Status", "Accepted", "Completeness"]}
    rows={data.pipeline_runs.map((item) => [item.started_at.replace("T", " ").slice(0, 16), item.source, item.status,
      item.quality?.accepted ?? "—", pct(item.quality?.completeness, 0)])} /> : <Status empty="No ingestion runs are recorded." />}</Card>
    <Card title="Active models">{data.champions.length ? <Table headers={["Horizon", "Version", "Created"]}
      rows={data.champions.map((item) => [item.horizon + "D", item.version, displayDate(item.created_at)])} />
      : <Status empty="No models have been promoted." />}</Card>
    <Card title="Matured forecasts and drift"><Table headers={["Version", "Forecasts", "Matured", "Accuracy", "Probability PSI", "Retraining"]}
      rows={Object.entries(data.forecasts_by_model).map(([version, row]) => [version, row.recent_forecasts, row.matured,
        pct(row.realized.accuracy, 1), number(row.prediction_psi, 3), row.retraining_eligible ? "Eligible" : "—"])} />
      <p className="footnote">PSI threshold {number(data.drift_threshold)} · drift requires at least 50 observations per model.</p></Card>
    <Card title="Batch inference"><Table headers={["Started", "Status", "Missing features", "Written"]}
      rows={data.inference_runs.map((item) => [item.started_at.replace("T", " ").slice(0, 16), item.status, pct(item.missing_rate, 1), item.predictions_written])} /></Card>
  </div>;
}

function Watchlist({ instrument, token }: { instrument: Instrument; token: string | null }) {
  const [revision, setRevision] = useState(0);
  const [message, setMessage] = useState("");
  const result = useData<Items<Watch>>(token ? "/watchlist" : null, revision, token ?? undefined);
  async function update(id: string, method: string) {
    if (!token) return;
    setMessage("");
    try {
      await request("/watchlist/" + id, { method, headers: authHeader(token) });
      setRevision((value) => value + 1);
    } catch (error) { setMessage((error as Error).message); }
  }
  return <Card title="Saved instruments" aside={token && <button className="primary" onClick={() => void update(instrument.id, "PUT")}>
    <Star size={15} /> Save {short(instrument.id)}</button>}>
    {message && <Status error={message} />}
    {!token ? <Status empty="Sign in to save instruments to your watchlist." /> : result.data?.items.length ?
      <Table headers={["Ticker", "Instrument", "Type", "Saved", "Action"]} rows={result.data.items.map((item) =>
        [short(item.id), item.name, item.kind, displayDate(item.created_at), <button className="text-button" onClick={() => void update(item.id, "DELETE")}>Remove</button>])} />
      : <Status error={result.error} loading={!result.data} empty="Your watchlist is empty." />}
  </Card>;
}

function Assistant({ instrument, instruments, token }: { instrument: Instrument; instruments: Instrument[]; token: string | null }) {
  const [question, setQuestion] = useState("");
  const [comparison, setComparison] = useState("");
  const [response, setResponse] = useState<Research | null>(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!token || pending) return;
    setPending(true);
    setResponse(null);
    setError("");
    try {
      setResponse(await request<Research>("/assistant", { method: "POST", headers: authHeader(token),
        body: JSON.stringify({ question, instruments: comparison ? [instrument.id, comparison] : [instrument.id] }) }));
    } catch (failure) { setError((failure as Error).message); }
    finally { setPending(false); }
  }
  return <div className="workspace-grid"><Card title={`Research ${instrument.name}`}>
    <form className="assistant-form" onSubmit={submit}>
      <label htmlFor="question">Research question</label>
      <textarea id="question" value={question} onChange={(e) => setQuestion(e.target.value)}
        placeholder="What drove the latest forecast, and how uncertain is it?" minLength={4} maxLength={700} required />
      <label htmlFor="comparison">Comparison instrument</label><select id="comparison" value={comparison} onChange={(e) => setComparison(e.target.value)}>
        <option value="">None</option>{instruments.filter((item) => item.id !== instrument.id).map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
      </select>
      <button className="primary" disabled={!token || pending}><Sparkles size={15} />{pending ? "Reviewing observations…" : "Run research"}</button>
    </form>
    {!token && <p className="footnote">Sign in to use the free research assistant.</p>}
    {error && <Status error={error} />}
    {response && <article className="answer"><h3>Model interpretation</h3><p>{response.interpretation}</p>
      <small>{displayDate(response.generated_at)} · {response.model}</small></article>}
  </Card><Card title="Measured sources">{response ? <div className="sources">{response.measured_context.map((item) =>
    <article key={item.id}>{item.url ? <a href={item.url} rel="noreferrer" target="_blank">{item.headline || item.id}</a> : <strong>{item.headline || item.id}</strong>}
      <small>{displayDate(item.timestamp)} · {item.publisher || item.source || "FinSight records"}</small></article>)}</div>
    : <Status empty="Sources and observation timestamps appear with the response." />}</Card></div>;
}

const pageCopy: Record<Page, string> = {
  overview: "Track historical market activity, forecasts and company news.",
  analytics: "Explore price history, technical indicators and matched benchmarks.",
  predictions: "Compare probabilistic forecasts across exchange-session horizons.",
  news: "Review company-matched headlines and time-windowed sentiment.",
  backtests: "Inspect saved out-of-sample simulations and execution assumptions.",
  evaluation: "Review chronological holdout results, probability calibration and model comparisons.",
  monitor: "Inspect pipeline runs, model versions and matured outcomes.",
  watchlist: "Keep the instruments you follow in one place.",
  assistant: "Ask questions grounded in stored prices, forecasts, news and simulations.",
};

function App() {
  const [page, setPage] = useState<Page>(pageFromHash);
  const [selected, setSelected] = useState("DEMO:ATLAS");
  const [menuOpen, setMenuOpen] = useState(false);
  const [token, setToken] = useState<string | null>(null);
  const [showLogin, setShowLogin] = useState(false);
  const [loginError, setLoginError] = useState("");
  const [signingIn, setSigningIn] = useState(false);
  const instruments = useData<Items<Instrument> & { mode: string }>("/instruments");
  const items = instruments.data?.items ?? [];
  const current = items.find((item) => item.id === selected) ?? items[0];
  useEffect(() => {
    const onHash = () => { setPage(pageFromHash()); setMenuOpen(false); };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  useEffect(() => {
    const subscription = auth?.auth.onAuthStateChange((_event, session) => setToken(session?.access_token ?? null));
    return () => subscription?.data.subscription.unsubscribe();
  }, []);
  async function login(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!auth || signingIn) return;
    const data = new FormData(event.currentTarget);
    setSigningIn(true);
    setLoginError("");
    try {
      const { error } = await auth.auth.signInWithPassword({ email: String(data.get("email")), password: String(data.get("password")) });
      if (error) throw error;
      setShowLogin(false);
    } catch { setLoginError("Sign-in failed. Check your credentials and try again."); }
    finally { setSigningIn(false); }
  }
  const navigate = (id: Page) => { window.location.hash = id; setPage(id); setMenuOpen(false); };
  const title = pages.find((item) => item.id === page)?.name;
  return <div className="shell">
    <a className="skip-link" href="#main-content">Skip to content</a>
    <aside className={"sidebar " + (menuOpen ? "expanded" : "")}>
      <a className="brand" href="#overview" onClick={() => navigate("overview")}><span className="brand-icon"><Activity size={24} /></span>
        <span>FinSight <b>AI</b><small>RESEARCH WORKSPACE</small></span></a>
      <nav aria-label="Workspace pages"><p>Workspace</p>{pages.map(({ id, name, icon: Icon }) =>
        <a href={"#" + id} key={id} aria-current={page === id ? "page" : undefined} onClick={() => navigate(id)}>
          <Icon size={18} /><span>{name}</span>
        </a>)}</nav>
      <div className="sidebar-note"><CircleHelp size={18} /><span>Historical research<small>Probabilistic outputs</small></span></div>
    </aside>
    <div className="main-shell">
      <header className="topbar">
        <button className="icon-button mobile-menu" aria-label="Toggle workspace menu" aria-expanded={menuOpen} onClick={() => setMenuOpen(!menuOpen)}>
          {menuOpen ? <X size={19} /> : <Menu size={19} />}</button>
        <div className="breadcrumb"><Layers3 size={15} /> Workspace <span>/</span> <strong>{title}</strong></div>
        <div className="top-actions">
          {current && <label className="symbol-picker"><span className="sr-only">Select instrument</span>
            <select value={current.id} onChange={(e) => setSelected(e.target.value)}>{items.map((item) =>
              <option key={item.id} value={item.id}>{short(item.id)} · {item.name}</option>)}</select><ChevronDown size={14} />
          </label>}
          <button className="icon-button activity-button" aria-label="View pipeline monitoring" onClick={() => navigate("monitor")}><Bell size={18} /></button>
          <button className="button" onClick={() => token ? void auth?.auth.signOut() : setShowLogin(true)}>
            <LogIn size={16} /> <span>{token ? "Sign out" : "Sign in"}</span></button>
        </div>
      </header>
      <main id="main-content" tabIndex={-1}>
        <div className="page-intro"><div><h1>{title}</h1><p>{pageCopy[page]}</p></div>
          {instruments.data && <div className={`mode ${instruments.data.mode}`}><i />
            {instruments.data.mode === "demo" ? "Synthetic sample data" : "Historical research data"}</div>}
        </div>
        {!current && page !== "evaluation" ? <Card><Status error={instruments.error} loading={!instruments.data} empty="No active instruments found." /></Card> : null}
        {page === "evaluation" && <Evaluation />}
        {current && page === "overview" && <Overview instrument={current} items={items} select={setSelected} navigate={navigate} />}
        {current && page === "analytics" && <Analytics instrument={current} />}
        {current && page === "predictions" && <Predictions instrument={current} />}
        {current && page === "news" && <NewsPage key={current.id} instrument={current} />}
        {current && page === "backtests" && <Backtests instrument={current} />}
        {current && page === "monitor" && <Monitoring instrument={current} />}
        {current && page === "watchlist" && <Watchlist instrument={current} token={token} />}
        {current && page === "assistant" && <Assistant key={current.id} instrument={current} instruments={items} token={token} />}
      </main>
    </div>
    {showLogin && <div className="modal-backdrop" onKeyDown={(event) => { if (event.key === "Escape") setShowLogin(false); }}>
      <section className="card modal" role="dialog" aria-modal="true" aria-labelledby="login-title">
        <div className="card-heading"><h2 id="login-title">Sign in</h2><button autoFocus className="icon-button" aria-label="Close sign-in" onClick={() => setShowLogin(false)}><X size={18} /></button></div>
        {auth ? <form className="assistant-form" onSubmit={login}>
          <label htmlFor="email">Email</label><input type="email" id="email" name="email" autoComplete="email" required />
          <label htmlFor="password">Password</label><input type="password" id="password" name="password" autoComplete="current-password" required />
          {loginError && <Status error={loginError} />}<button className="primary" disabled={signingIn}>{signingIn ? "Signing in…" : "Sign in"}</button>
        </form> : <Status empty="Sign-in is unavailable in this deployment." />}
      </section>
    </div>}
  </div>;
}

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
