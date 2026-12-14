// Small helpers for talking to the Python API.

async function request(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Could not reach the server. Is api.py running?");
  }
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch { /* keep the default message */ }
    throw new Error(detail);
  }
  return response.json();
}

function query(params) {
  const search = new URLSearchParams();
  Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== "") search.set(key, value);
  });
  const text = search.toString();
  return text ? `?${text}` : "";
}

const post = (path, body) =>
  request(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const api = {
  meta: () => request("/api/meta"),
  overview: (filters) => request(`/api/overview${query(filterParams(filters))}`),
  reviews: (filters, extra) => request(`/api/reviews${query({ ...filterParams(filters), ...extra })}`),
  reviewsCsvUrl: (filters, extra) => `/api/reviews.csv${query({ ...filterParams(filters), ...extra })}`,
  predict: (review) => post("/api/predict", { review }),
  preprocess: (review) => post("/api/preprocess", { review }),
  predictBatch: (reviews) => post("/api/predict-batch", { reviews }),
  live: (appId, limit) => request(`/api/live${query({ app_id: appId, limit })}`),
  model: () => request("/api/model"),
};

// games is a list of short names; an empty list means "none selected".
function filterParams({ games, allGames, years, sentiment }) {
  const params = { sentiment };
  if (games && allGames && games.length !== allGames.length) params.games = games.length ? games.join("|") : "none";
  if (years) { params.year_from = years[0]; params.year_to = years[1]; }
  return params;
}

export const COLORS = { positive: "#257de0", negative: "#f47230", grey: "#a3a3a3", ink: "#171717" };

export const pct = (value, digits = 0) =>
  value === null || value === undefined || Number.isNaN(value) ? "–" : `${(value * 100).toFixed(digits)}%`;

export const num = (value) => (value === null || value === undefined ? "–" : Math.round(value).toLocaleString("en-US"));

export function downloadCsv(filename, rows, columns) {
  const escape = (v) => {
    const text = v === null || v === undefined ? "" : String(v);
    return /[",\n\r]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  };
  const lines = [columns.join(","), ...rows.map((row) => columns.map((c) => escape(row[c])).join(","))];
  const blob = new Blob(["\ufeff" + lines.join("\r\n")], { type: "text/csv;charset=utf-8" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = filename;
  link.click();
  URL.revokeObjectURL(link.href);
}

// Ten equal-width bins of predicted probability, for a histogram.
export function probabilityBins(rows) {
  const bins = Array.from({ length: 10 }, (_, i) => ({ range: `${i * 10}–${i * 10 + 10}`, reviews: 0, mid: i / 10 + 0.05 }));
  rows.forEach((row) => {
    const p = row.probability_positive;
    if (p === null || p === undefined) return;
    bins[Math.min(9, Math.floor(p * 10))].reviews += 1;
  });
  return bins;
}
