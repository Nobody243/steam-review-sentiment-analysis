import { AlertTriangle, ChevronLeft, ChevronRight, Loader2 } from "lucide-react";
import { COLORS } from "./api.js";

export function Card({ title, subtitle, action, children, className = "" }) {
  return (
    <section className={`card ${className}`}>
      {(title || action) && (
        <header className="card-head">
          <div>
            {title && <h3>{title}</h3>}
            {subtitle && <p className="muted">{subtitle}</p>}
          </div>
          {action}
        </header>
      )}
      {children}
    </section>
  );
}

export function Kpi({ icon: Icon, label, value, hint, tone = "blue" }) {
  return (
    <div className="kpi">
      <div className={`kpi-icon tone-${tone}`}>{Icon && <Icon size={20} />}</div>
      <div>
        <p className="kpi-label">{label}</p>
        <p className="kpi-value">{value}</p>
        {hint && <p className="kpi-hint">{hint}</p>}
      </div>
    </div>
  );
}

export function Segmented({ options, value, onChange, label }) {
  return (
    <div className="segmented" role="group" aria-label={label}>
      {options.map((option) => {
        const [key, text] = Array.isArray(option) ? option : [option, option];
        return (
          <button key={key} type="button" className={value === key ? "on" : ""} aria-pressed={value === key}
                  onClick={() => onChange(key)}>
            {text}
          </button>
        );
      })}
    </div>
  );
}

export function Chips({ options, selected, onChange, label }) {
  const toggle = (option) =>
    onChange(selected.includes(option) ? selected.filter((o) => o !== option) : options.filter((o) => o === option || selected.includes(o)));
  const all = selected.length === options.length;
  return (
    <div className="chips" role="group" aria-label={label}>
      {options.map((option) => (
        <button key={option} type="button" className={`chip ${selected.includes(option) ? "on" : ""}`}
                aria-pressed={selected.includes(option)} onClick={() => toggle(option)}>
          {option}
        </button>
      ))}
      <button type="button" className="chip ghost" onClick={() => onChange(all ? [] : options)}>
        {all ? "Clear" : "Select all"}
      </button>
    </div>
  );
}

export function Badge({ sentiment }) {
  const label = sentiment === "unknown" ? "not judged" : sentiment;
  return <span className={`badge badge-${sentiment}`}>{label}</span>;
}

export function Spinner({ label = "Loading" }) {
  return (
    <div className="state" role="status">
      <Loader2 className="spin" size={22} />
      <span>{label}…</span>
    </div>
  );
}

export function ErrorBox({ message }) {
  return (
    <div className="state error" role="alert">
      <AlertTriangle size={20} />
      <span>{message}</span>
    </div>
  );
}

export function Empty({ children }) {
  return <div className="state">{children}</div>;
}

export function Field({ label, children }) {
  return (
    <label className="field">
      <span>{label}</span>
      {children}
    </label>
  );
}

export function Pagination({ page, pageSize, total, onChange }) {
  const pages = Math.max(1, Math.ceil(total / pageSize));
  const from = total === 0 ? 0 : (page - 1) * pageSize + 1;
  const to = Math.min(total, page * pageSize);
  return (
    <div className="pagination">
      <span className="muted">{from.toLocaleString()}–{to.toLocaleString()} of {total.toLocaleString()}</span>
      <div>
        <button type="button" className="btn small" disabled={page <= 1} onClick={() => onChange(page - 1)}>
          <ChevronLeft size={16} /> Previous
        </button>
        <span className="muted page-of">Page {page} of {pages.toLocaleString()}</span>
        <button type="button" className="btn small" disabled={page >= pages} onClick={() => onChange(page + 1)}>
          Next <ChevronRight size={16} />
        </button>
      </div>
    </div>
  );
}

// A two-colour bar showing the positive / negative split, with labels.
export function SplitBar({ positive, caption }) {
  if (positive === null || positive === undefined) return null;
  const p = Math.round(positive * 100);
  return (
    <div className="split">
      {caption && <p className="split-caption">{caption}</p>}
      <div className="split-bar" role="img" aria-label={`${p}% positive, ${100 - p}% negative`}>
        <div style={{ width: `${p}%`, background: COLORS.positive }}>{p >= 25 ? `${p}% positive` : p >= 8 ? `${p}%` : null}</div>
        <div style={{ width: `${100 - p}%`, background: COLORS.negative }}>{100 - p >= 25 ? `${100 - p}% negative` : 100 - p >= 8 ? `${100 - p}%` : null}</div>
      </div>
    </div>
  );
}

// Half-circle gauge for the probability that a review is positive.
export function Gauge({ value }) {
  const radius = 80, cx = 100, cy = 100;
  const angle = Math.PI * (1 - value);
  const x = cx + radius * Math.cos(angle), y = cy - radius * Math.sin(angle);
  const color = value >= 0.5 ? COLORS.positive : COLORS.negative;
  return (
    <svg viewBox="0 0 200 118" className="gauge" role="img" aria-label={`${Math.round(value * 100)}% chance of positive`}>
      <path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="#e6eaf1" strokeWidth="16" strokeLinecap="round" />
      {value > 0.005 && (
        <path d={`M 20 100 A 80 80 0 0 1 ${x.toFixed(2)} ${y.toFixed(2)}`} fill="none" stroke={color} strokeWidth="16" strokeLinecap="round" />
      )}
      <line x1="100" y1="12" x2="100" y2="28" stroke="#8a94a6" strokeWidth="2" />
      <text x="100" y="88" textAnchor="middle" className="gauge-value">{Math.round(value * 100)}%</text>
      <text x="100" y="108" textAnchor="middle" className="gauge-label">chance of positive</text>
      <text x="18" y="116" textAnchor="middle" className="gauge-tick">0</text>
      <text x="182" y="116" textAnchor="middle" className="gauge-tick">100</text>
    </svg>
  );
}
