import { useEffect, useRef } from "react";
import { AreaSeries, CandlestickSeries, ColorType, LineSeries, createChart, type Time } from "lightweight-charts";
import type { Bar } from "./data";

type Point = { time: Time; value: number };
type Series = { data: Point[]; name: string; color: string };

export function Chart({ bars, series, label }: { bars?: Bar[]; series?: Series[]; label: string }) {
  const element = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!element.current) return;
    const chart = createChart(element.current, {
      autoSize: true,
      layout: { background: { type: ColorType.Solid, color: "#101822" }, textColor: "#92a2b6" },
      grid: { vertLines: { color: "#1c2837" }, horzLines: { color: "#1c2837" } },
      rightPriceScale: { borderColor: "#273547" },
      timeScale: { borderColor: "#273547", timeVisible: false },
      crosshair: { vertLine: { labelBackgroundColor: "#126d64" }, horzLine: { labelBackgroundColor: "#126d64" } },
    });
    if (bars?.length) {
      const candle = chart.addSeries(CandlestickSeries, {
        upColor: "#31d7b0", downColor: "#f47e8c", borderVisible: false,
        wickUpColor: "#31d7b0", wickDownColor: "#f47e8c",
      });
      candle.setData(bars.map((bar) => ({ time: bar.session_date, open: bar.open, high: bar.high, low: bar.low, close: bar.close })));
    }
    series?.forEach((item, index) => {
      const plot = index === 0 ? chart.addSeries(AreaSeries, {
        lineColor: item.color, topColor: item.color + "33", bottomColor: item.color + "02", lineWidth: 2,
      }) : chart.addSeries(LineSeries, { color: item.color, lineWidth: 2 });
      plot.setData(item.data);
    });
    chart.timeScale().fitContent();
    return () => chart.remove();
  }, [bars, series]);
  return <div className="chart" ref={element} role="img" aria-label={label} />;
}

export function Reliability({ points }: { points: { mean_probability: number; fraction_positive: number; count: number }[] }) {
  return (
    <svg viewBox="0 0 250 210" className="reliability" role="img" aria-label="Reliability diagram comparing predicted probability and observed frequency">
      <path d="M30 15V180H232 M30 180L230 20" stroke="#43546a" fill="none" strokeDasharray="4 4" />
      <text x="30" y="200">0%</text><text x="196" y="200">100%</text>
      {points.map((p, index) => <circle key={index} cx={30 + 200 * p.mean_probability} cy={180 - 160 * p.fraction_positive}
        r={Math.min(7, Math.max(3, Math.sqrt(p.count) / 2))} fill="#42d9b7">
        <title>{Math.round(p.mean_probability * 100)}% predicted, {Math.round(p.fraction_positive * 100)}% observed, {p.count} forecasts</title>
      </circle>)}
    </svg>
  );
}
