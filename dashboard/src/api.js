// Thin client for the ForecastForge FastAPI backend.
// Vite proxies /api/* -> http://127.0.0.1:8000 in dev (see vite.config.js).
const BASE = "/api";

export async function getSeries() {
  const r = await fetch(`${BASE}/series`);
  if (!r.ok) throw new Error("failed to load series");
  return r.json();
}

export async function getForecast(seriesId) {
  const r = await fetch(`${BASE}/forecast/${seriesId}`);
  if (!r.ok) throw new Error("failed to load forecast");
  return r.json();
}

export async function getBacktest(seriesId) {
  const r = await fetch(`${BASE}/backtest/${seriesId}`);
  if (!r.ok) throw new Error("failed to load backtest");
  return r.json();
}
