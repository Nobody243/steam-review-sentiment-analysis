import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, LabelList, Legend, ReferenceLine,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { COLORS, pct } from "./api.js";

const axis = { fontSize: 12, fill: "#666666" };
const grid = "#ededed";

function Tip({ active, payload, label, format = (v) => v, title }) {
  if (!active || !payload || !payload.length) return null;
  return (
    <div className="tip">
      <p className="tip-title">{title ? title(label, payload) : label}</p>
      {payload.map((item) => (
        <p key={item.dataKey + item.name}>
          <span className="dot" style={{ background: item.color || item.payload.fill }} />
          {item.name}: <b>{format(item.value, item)}</b>
        </p>
      ))}
    </div>
  );
}

// Horizontal bars, one colour, value label at the end.
export function HBars({ data, labelKey, valueKey, color, format = pct, name, height, domain, labelWidth = 110 }) {
  return (
    <ResponsiveContainer width="100%" height={height || Math.max(180, data.length * 30 + 30)}>
      <BarChart data={data} layout="vertical" margin={{ left: 4, right: 48, top: 4, bottom: 4 }}>
        <CartesianGrid horizontal={false} stroke={grid} />
        <XAxis type="number" tick={axis} tickFormatter={(v) => format(v)} domain={domain || [0, "auto"]} axisLine={false} tickLine={false} />
        <YAxis type="category" dataKey={labelKey} tick={axis} width={labelWidth} axisLine={false} tickLine={false} interval={0} />
        <Tooltip cursor={{ fill: "#f5f5f5" }} content={<Tip format={(v) => format(v, 1)} />} />
        <Bar dataKey={valueKey} name={name || valueKey} fill={color} radius={[0, 4, 4, 0]} barSize={18} isAnimationActive={false}>
          <LabelList dataKey={valueKey} position="right" formatter={(v) => format(v)} style={{ fontSize: 12, fill: COLORS.ink }} />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

// Vertical bars with positive and negative side by side.
export function SentimentBars({ data, xKey, format = pct, height = 260, yLabel }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ left: 0, right: 8, top: 8, bottom: 4 }} barGap={3}>
        <CartesianGrid vertical={false} stroke={grid} />
        <XAxis dataKey={xKey} tick={axis} axisLine={{ stroke: "#d4d4d4" }} tickLine={false} interval={0} />
        <YAxis tick={axis} tickFormatter={(v) => format(v)} axisLine={false} tickLine={false} width={48}
               label={yLabel ? { value: yLabel, angle: -90, position: "insideLeft", style: { ...axis, textAnchor: "middle" }, offset: 12 } : undefined} />
        <Tooltip cursor={{ fill: "#f5f5f5" }} content={<Tip format={(v) => format(v, 1)} />} />
        <Legend iconType="circle" iconSize={9} wrapperStyle={{ fontSize: 12 }} verticalAlign="top" align="right" />
        <Bar dataKey="positive" name="positive" fill={COLORS.positive} radius={[4, 4, 0, 0]} isAnimationActive={false} />
        <Bar dataKey="negative" name="negative" fill={COLORS.negative} radius={[4, 4, 0, 0]} isAnimationActive={false} />
      </BarChart>
    </ResponsiveContainer>
  );
}

export function SimpleBars({ data, xKey, valueKey, color, format = pct, height = 250, name, domain, colorBy }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ left: 0, right: 8, top: 20, bottom: 4 }}>
        <CartesianGrid vertical={false} stroke={grid} />
        <XAxis dataKey={xKey} tick={axis} axisLine={{ stroke: "#d4d4d4" }} tickLine={false} interval={0} />
        <YAxis tick={axis} tickFormatter={(v) => format(v)} axisLine={false} tickLine={false} width={48} domain={domain || [0, "auto"]} allowDecimals={false} />
        <Tooltip cursor={{ fill: "#f5f5f5" }} content={<Tip format={(v) => format(v, 1)} />} />
        <Bar dataKey={valueKey} name={name || valueKey} fill={color} radius={[4, 4, 0, 0]} maxBarSize={56} isAnimationActive={false}>
          {colorBy && data.map((row, i) => <Cell key={i} fill={colorBy(row)} />)}
          <LabelList dataKey={valueKey} position="top" formatter={(v) => format(v)} style={{ fontSize: 12, fill: COLORS.ink }} />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function YearArea({ data, height = 250 }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <AreaChart data={data} margin={{ left: 0, right: 8, top: 8, bottom: 4 }}>
        <CartesianGrid vertical={false} stroke={grid} />
        <XAxis dataKey="year" tick={axis} axisLine={{ stroke: "#d4d4d4" }} tickLine={false} />
        <YAxis tick={axis} axisLine={false} tickLine={false} width={48} tickFormatter={(v) => v.toLocaleString()} />
        <Tooltip content={<Tip format={(v) => v.toLocaleString()} />} />
        <Legend iconType="circle" iconSize={9} wrapperStyle={{ fontSize: 12 }} verticalAlign="top" align="right" />
        <Area type="monotone" dataKey="positive" name="positive" stackId="1" stroke={COLORS.positive} fill={COLORS.positive} fillOpacity={0.75} isAnimationActive={false} />
        <Area type="monotone" dataKey="negative" name="negative" stackId="1" stroke={COLORS.negative} fill={COLORS.negative} fillOpacity={0.75} isAnimationActive={false} />
      </AreaChart>
    </ResponsiveContainer>
  );
}

// Bars going left (negative push) or right (positive push) from a centre line.
export function Diverging({ data, labelKey, valueKey, height, labelWidth = 120 }) {
  const limit = Math.max(0.05, ...data.map((d) => Math.abs(d[valueKey]))) * 1.15;
  return (
    <ResponsiveContainer width="100%" height={height || Math.max(160, data.length * 30 + 40)}>
      <BarChart data={data} layout="vertical" margin={{ left: 4, right: 16, top: 4, bottom: 4 }}>
        <CartesianGrid horizontal={false} stroke={grid} />
        <XAxis type="number" domain={[-limit, limit]} tick={axis} tickFormatter={(v) => v.toFixed(1)} axisLine={false} tickLine={false} />
        <YAxis type="category" dataKey={labelKey} tick={axis} width={labelWidth} axisLine={false} tickLine={false} interval={0} />
        <Tooltip cursor={{ fill: "#f5f5f5" }}
                 content={<Tip format={(v) => `${v > 0 ? "+" : ""}${v.toFixed(3)} (${v > 0 ? "towards positive" : "towards negative"})`} />} />
        <ReferenceLine x={0} stroke="#737373" />
        <Bar dataKey={valueKey} name="push" barSize={18} isAnimationActive={false}>
          {data.map((row, i) => (
            <Cell key={i} fill={row[valueKey] > 0 ? COLORS.positive : COLORS.negative} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

// Grouped bars for comparing models across train / validation / test.
// Axis label that breaks a two-word name over two lines so neighbours do not collide.
function WrapTick({ x, y, payload }) {
  const words = String(payload.value).split(" ");
  const lines = words.length > 1 ? [words[0], words.slice(1).join(" ")] : words;
  return (
    <text x={x} y={y + 12} textAnchor="middle" fontSize={11} fill={axis.fill}>
      {lines.map((line, i) => <tspan key={i} x={x} dy={i ? 13 : 0}>{line}</tspan>)}
    </text>
  );
}

export function ModelBars({ data, height = 300 }) {
  const shades = { train: "#d4d4d4", validation: "#7fb2ee", test: COLORS.positive };
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ left: 0, right: 8, top: 8, bottom: 4 }} barGap={2}>
        <CartesianGrid vertical={false} stroke={grid} />
        <XAxis dataKey="model" tick={<WrapTick />} height={40} axisLine={{ stroke: "#d4d4d4" }} tickLine={false} interval={0} />
        <YAxis tick={axis} tickFormatter={(v) => pct(v)} axisLine={false} tickLine={false} width={48} domain={[0, 1]} />
        <Tooltip cursor={{ fill: "#f5f5f5" }} content={<Tip format={(v) => pct(v, 1)} />} />
        <Legend iconType="circle" iconSize={9} wrapperStyle={{ fontSize: 12 }} verticalAlign="top" align="right" />
        <Bar dataKey="train" name="training" fill={shades.train} radius={[3, 3, 0, 0]} isAnimationActive={false} />
        <Bar dataKey="validation" name="validation" fill={shades.validation} radius={[3, 3, 0, 0]} isAnimationActive={false} />
        <Bar dataKey="test" name="test" fill={shades.test} radius={[3, 3, 0, 0]} isAnimationActive={false} />
      </BarChart>
    </ResponsiveContainer>
  );
}

// Turns [{key, sentiment, value}] rows into [{key, positive, negative}] for the grouped charts.
export function pivotSentiment(rows, key, value, order) {
  const map = new Map();
  rows.forEach((row) => {
    if (!map.has(row[key])) map.set(row[key], { [key]: row[key], positive: 0, negative: 0 });
    map.get(row[key])[row.sentiment] = row[value];
  });
  const out = [...map.values()];
  if (order) out.sort((a, b) => order.indexOf(a[key]) - order.indexOf(b[key]));
  return out;
}
