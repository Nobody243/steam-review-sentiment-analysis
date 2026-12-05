import { Chips, Field, Segmented } from "./ui.jsx";

export const SENTIMENT_OPTIONS = [["all", "All"], ["positive", "Positive"], ["negative", "Negative"]];

export function emptyFilters(meta) {
  return { games: meta.games, allGames: meta.games, years: meta.years, sentiment: "all" };
}

// Game chips, sentiment switch and a year range, shared by the Overview and the Data explorer.
export function FilterBar({ meta, filters, onChange, children }) {
  const years = [];
  for (let y = meta.years[0]; y <= meta.years[1]; y += 1) years.push(y);
  const set = (patch) => onChange({ ...filters, ...patch });
  return (
    <div className="filters card">
      <div className="filter-row">
        <Field label="Games">
          <Chips options={meta.games} selected={filters.games} onChange={(games) => set({ games })} label="Games" />
        </Field>
      </div>
      <div className="filter-row wrap">
        <Field label="Sentiment">
          <Segmented options={SENTIMENT_OPTIONS} value={filters.sentiment} onChange={(sentiment) => set({ sentiment })} label="Sentiment" />
        </Field>
        <Field label="From year">
          <select value={filters.years[0]} onChange={(e) => set({ years: [Number(e.target.value), Math.max(Number(e.target.value), filters.years[1])] })}>
            {years.map((y) => <option key={y}>{y}</option>)}
          </select>
        </Field>
        <Field label="To year">
          <select value={filters.years[1]} onChange={(e) => set({ years: [Math.min(Number(e.target.value), filters.years[0]), Number(e.target.value)] })}>
            {years.map((y) => <option key={y}>{y}</option>)}
          </select>
        </Field>
        {children}
      </div>
    </div>
  );
}
