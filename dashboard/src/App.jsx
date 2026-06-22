import React, { useEffect, useState } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { getBacktest, getForecast, getSeries } from "./api.js";

const METRICS = ["wmape", "smape", "mase", "pinball", "coverage"];

function ForecastChart({ data }) {
  // Build a single timeline: history then forecast horizon with intervals.
  const rows = [];
  data.history_dates.forEach((d, i) =>
    rows.push({ label: d, actual: data.history_values[i] })
  );
  data.points.forEach((p) =>
    rows.push({
      label: `+${p.h + 1}`,
      yhat: p.yhat,
      band: [p.lower, p.upper],
      lower: p.lower,
      upper: p.upper,
    })
  );
  return (
    <ResponsiveContainer width="100%" height={340}>
      <ComposedChart data={rows}>
        <CartesianGrid stroke="#2a2e3a" />
        <XAxis dataKey="label" tick={{ fill: "#8a90a2", fontSize: 11 }} minTickGap={28} />
        <YAxis tick={{ fill: "#8a90a2", fontSize: 11 }} />
        <Tooltip contentStyle={{ background: "#1a1d27", border: "1px solid #2a2e3a" }} />
        <Legend />
        <Area
          type="monotone"
          dataKey="band"
          stroke="none"
          fill="#5b8def"
          fillOpacity={0.18}
          name="interval"
          isAnimationActive={false}
        />
        <Line type="monotone" dataKey="actual" stroke="#e6e8ef" dot={false} name="actual" />
        <Line type="monotone" dataKey="yhat" stroke="#5b8def" dot={false} name="forecast" />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

function Leaderboard({ scores, champion }) {
  const models = Object.keys(scores);
  return (
    <table>
      <thead>
        <tr>
          <th>model</th>
          {METRICS.map((m) => (
            <th key={m}>{m}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {models.map((m) => (
          <tr key={m} className={m === champion ? "champion" : ""}>
            <td>{m}</td>
            {METRICS.map((k) => (
              <td key={k}>{scores[m][k] != null ? scores[m][k].toFixed(3) : "—"}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export default function App() {
  const [series, setSeries] = useState([]);
  const [selected, setSelected] = useState("");
  const [forecast, setForecast] = useState(null);
  const [backtest, setBacktest] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    getSeries()
      .then((d) => {
        setSeries(d.series);
        if (d.series.length) setSelected(d.series[0]);
      })
      .catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    if (!selected) return;
    setLoading(true);
    setError("");
    Promise.all([getForecast(selected), getBacktest(selected)])
      .then(([f, b]) => {
        setForecast(f);
        setBacktest(b);
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, [selected]);

  return (
    <div>
      <header>
        <h1>ForecastForge</h1>
        <p>Rolling-origin backtesting · conformal intervals · hierarchical reconciliation</p>
      </header>
      <div className="layout">
        <div className="sidebar">
          <div className="panel">
            <h2>Series</h2>
            <select value={selected} onChange={(e) => setSelected(e.target.value)}>
              {series.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
            {forecast && (
              <p style={{ marginTop: 12 }}>
                champion <span className="badge">{forecast.champion}</span>
              </p>
            )}
          </div>
        </div>
        <div className="main">
          {error && <div className="panel" style={{ color: "#ff6b6b" }}>{error}</div>}
          {loading && <div className="panel loading">loading…</div>}
          {forecast && (
            <div className="panel">
              <h2>Actual vs forecast ({forecast.horizon}-step horizon)</h2>
              <ForecastChart data={forecast} />
            </div>
          )}
          {backtest && (
            <div className="panel">
              <h2>Backtest leaderboard</h2>
              <Leaderboard scores={backtest.scores} champion={backtest.champion} />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
