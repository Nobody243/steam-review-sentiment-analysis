import { useRef, useState } from "react";
import Papa from "papaparse";
import { Download, HelpCircle, ListChecks, ThumbsDown, ThumbsUp, Upload } from "lucide-react";
import { api, COLORS, downloadCsv, pct, probabilityBins } from "../api.js";
import { Badge, Card, Empty, ErrorBox, Field, Kpi, Segmented, Spinner, SplitBar } from "../ui.jsx";
import { SimpleBars } from "../charts.jsx";

export default function Batch() {
  const [text, setText] = useState("");
  const [table, setTable] = useState(null);      // parsed CSV: {name, columns, rows}
  const [column, setColumn] = useState("");
  const [state, setState] = useState({ data: null, error: null, loading: false });
  const [show, setShow] = useState("all");
  const fileInput = useRef(null);

  const run = (reviews) => {
    if (!reviews.length) { setState({ data: null, error: "There are no reviews to analyse yet.", loading: false }); return; }
    setState({ data: null, error: null, loading: true });
    api.predictBatch(reviews)
      .then((data) => setState({ data, error: null, loading: false }))
      .catch((error) => setState({ data: null, error: error.message, loading: false }));
  };

  const onFile = (file) => {
    if (!file) return;
    Papa.parse(file, {
      header: true, skipEmptyLines: true,
      complete: ({ data, meta }) => {
        const columns = (meta.fields || []).filter((f) => data.some((row) => typeof row[f] === "string" && /[a-zA-Z]/.test(row[f])));
        if (!columns.length) { setTable(null); setState({ data: null, error: "That file has no text column.", loading: false }); return; }
        setTable({ name: file.name, columns, rows: data });
        setColumn(columns.includes("review") ? "review" : columns[0]);
        setState({ data: null, error: null, loading: false });
      },
      error: () => setState({ data: null, error: "Could not read that file.", loading: false }),
    });
  };

  const pasted = text.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  const { data, error, loading } = state;
  const judged = data ? data.counts.positive + data.counts.negative : 0;
  const rows = data ? data.rows.filter((r) => show === "all" || (show === "sure" ? r.confident : r.sentiment === show)) : [];

  return (
    <>
      <div className="grid two align-start">
        <Card title="Paste reviews" subtitle="One review per line">
          <textarea rows={8} value={text} onChange={(e) => setText(e.target.value)} aria-label="Reviews, one per line"
                    placeholder={"good game\nwaste of money\nnot bad at all"} />
          <div className="row between">
            <span className="muted">{pasted.length} review{pasted.length === 1 ? "" : "s"}</span>
            <button type="button" className="btn primary" disabled={loading || !pasted.length} onClick={() => run(pasted)}>
              <ListChecks size={16} /> Analyse pasted reviews
            </button>
          </div>
        </Card>
        <Card title="Or upload a CSV file" subtitle="Any file with a column of review text">
          <input ref={fileInput} type="file" accept=".csv,text/csv" hidden onChange={(e) => onFile(e.target.files[0])} />
          <button type="button" className="dropzone" onClick={() => fileInput.current.click()}>
            <Upload size={22} />
            <span>{table ? table.name : "Choose a CSV file"}</span>
            {table && <span className="muted">{table.rows.length.toLocaleString()} rows</span>}
          </button>
          {table && (
            <div className="row between end">
              <Field label="Column with the review text">
                <select value={column} onChange={(e) => setColumn(e.target.value)}>
                  {table.columns.map((c) => <option key={c}>{c}</option>)}
                </select>
              </Field>
              <button type="button" className="btn primary" disabled={loading}
                      onClick={() => run(table.rows.map((r) => String(r[column] ?? "")).filter((t) => t.trim()))}>
                <ListChecks size={16} /> Analyse file
              </button>
            </div>
          )}
        </Card>
      </div>

      {error && <ErrorBox message={error} />}
      {loading && <Spinner label="Running the model" />}
      {data && (
        <>
          {data.truncated && <p className="note">Only the first {data.limit.toLocaleString()} reviews were analysed.</p>}
          <div className="kpis three">
            <Kpi icon={ThumbsUp} label="Positive" value={data.counts.positive.toLocaleString()} hint={judged ? pct(data.counts.positive / judged) + " of judged" : ""} />
            <Kpi icon={ThumbsDown} label="Negative" value={data.counts.negative.toLocaleString()} tone="orange" hint={judged ? pct(data.counts.negative / judged) + " of judged" : ""} />
            <Kpi icon={HelpCircle} label="Confident answers" value={data.counts.confident.toLocaleString()} tone="grey"
                 hint={`${data.counts.unknown.toLocaleString()} could not be judged at all`} />
          </div>
          <div className="grid two">
            <Card title="Overall opinion">
              {judged ? <SplitBar positive={data.counts.positive / judged} /> : <Empty>No review could be judged.</Empty>}
              <p className="note">Reviews with no real words are left out of this split.</p>
            </Card>
            <Card title="How sure the model was" subtitle="Reviews by predicted chance of being positive (%)">
              <SimpleBars data={probabilityBins(data.rows)} xKey="range" valueKey="reviews" name="Reviews" height={200}
                          format={(v) => Math.round(v).toLocaleString()} colorBy={(row) => (row.mid >= 0.5 ? COLORS.positive : COLORS.negative)} />
            </Card>
          </div>
          <Card title={`${rows.length.toLocaleString()} result${rows.length === 1 ? "" : "s"}`}
                action={
                  <div className="row">
                    <Segmented label="Show" value={show} onChange={setShow}
                               options={[["all", "All"], ["positive", "Positive"], ["negative", "Negative"], ["sure", "Confident only"], ["unknown", "Not judged"]]} />
                    <button type="button" className="btn small"
                            onClick={() => downloadCsv("sentiment_predictions.csv", data.rows, ["review", "sentiment", "probability_positive", "confident"])}>
                      <Download size={15} /> CSV
                    </button>
                  </div>
                }>
            <div className="table-wrap tall">
              <table className="table">
                <thead><tr><th>Review</th><th>Prediction</th><th className="r">Chance of positive</th><th>Confident</th></tr></thead>
                <tbody>
                  {rows.map((row, i) => (
                    <tr key={i}>
                      <td className="clip wide">{row.review}</td>
                      <td><Badge sentiment={row.sentiment} /></td>
                      <td className="r">{pct(row.probability_positive, 1)}</td>
                      <td className={row.confident ? "" : "muted"}>{row.confident === null ? "–" : row.confident ? "yes" : "no"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}
    </>
  );
}
