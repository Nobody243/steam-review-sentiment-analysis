import { useState } from "react";
import { Check, Download, HelpCircle, RefreshCw, Target, ThumbsUp, Wand2, X as XIcon } from "lucide-react";
import { api, COLORS, downloadCsv, pct, probabilityBins } from "../api.js";
import { Badge, Card, ErrorBox, Field, Kpi, Segmented, Spinner, SplitBar } from "../ui.jsx";
import { SimpleBars } from "../charts.jsx";

export default function Live({ meta, onAnalyze }) {
  const [appId, setAppId] = useState(meta.steam_games[0].app_id);
  const [limit, setLimit] = useState(100);
  const [state, setState] = useState({ data: null, error: null, loading: false });
  const [show, setShow] = useState("all");

  const fetchLive = () => {
    setState((s) => ({ ...s, error: null, loading: true }));
    api.live(appId, limit)
      .then((data) => setState({ data, error: null, loading: false }))
      .catch((error) => setState({ data: null, error: error.message, loading: false }));
  };

  const { data, error, loading } = state;
  const s = data?.summary;
  const result = (row) => (row.correct === null ? "not judged" : row.correct ? "correct" : "wrong");
  const rows = data ? data.rows.filter((r) => show === "all" || (show === "sure" ? r.confident : result(r) === show)) : [];
  const dates = data ? data.rows.map((r) => r.posted).sort() : [];

  return (
    <>
      <div className="filters card">
        <div className="filter-row wrap end">
          <Field label="Game">
            <select value={appId} onChange={(e) => setAppId(Number(e.target.value))}>
              {meta.steam_games.map((g) => <option key={g.app_id} value={g.app_id}>{g.game}</option>)}
            </select>
          </Field>
          <Field label="Newest reviews to fetch">
            <Segmented label="How many" value={limit} onChange={setLimit} options={[[50, "50"], [100, "100"], [200, "200"], [300, "300"]]} />
          </Field>
          <button type="button" className="btn primary" onClick={fetchLive} disabled={loading}>
            <RefreshCw size={16} className={loading ? "spin" : ""} /> Fetch latest reviews
          </button>
        </div>
        <p className="note">Calls Steam’s public review API. Nothing is saved, and none of these reviews were used to train the model.</p>
      </div>

      {error && <ErrorBox message={error} />}
      {loading && !data && <Spinner label="Fetching the newest reviews from Steam" />}
      {data && (
        <div className={loading ? "dim" : ""}>
          <h2 className="section-title">{data.game}</h2>
          <p className="muted section-sub">{s.fetched} reviews posted between {dates[0]} and {dates[dates.length - 1]} (UTC)</p>
          <div className="kpis">
            <Kpi icon={ThumbsUp} label="Players who recommend it" value={pct(s.actual_positive_share)} hint="what they clicked" />
            <Kpi icon={Wand2} label="Model’s estimate" value={pct(s.predicted_positive_share)} hint="read from the text alone" />
            <Kpi icon={Target} label="Model accuracy here" value={pct(s.accuracy, 1)} hint={`on ${s.judged} judged reviews, ${s.unknown} had no usable words`} tone="green" />
            <Kpi icon={HelpCircle} label="Accuracy when confident" value={pct(s.confident_accuracy, 1)} hint={`on the ${s.confident} reviews it was sure about`} tone="grey" />
          </div>
          <div className="grid two">
            <Card title="Players against the model">
              <SplitBar positive={s.actual_positive_share} caption="What players clicked" />
              <SplitBar positive={s.predicted_positive_share} caption="What the model read from the text" />
              <SplitBar positive={data.steam_positive_share} caption="All reviews of this game on Steam" />
              <p className="note">Live reviews follow Steam’s natural mix, which is mostly positive, unlike our balanced training sample.</p>
            </Card>
            <Card title="How sure the model was" subtitle="Reviews by predicted chance of being positive (%)">
              <SimpleBars data={probabilityBins(data.rows)} xKey="range" valueKey="reviews" name="Reviews" height={230}
                          format={(v) => Math.round(v).toLocaleString()} colorBy={(row) => (row.mid >= 0.5 ? COLORS.positive : COLORS.negative)} />
            </Card>
          </div>
          <Card title={`${rows.length} review${rows.length === 1 ? "" : "s"}`}
                action={
                  <div className="row">
                    <Segmented label="Show" value={show} onChange={setShow}
                               options={[["all", "All"], ["correct", "Correct"], ["wrong", "Wrong"], ["sure", "Confident only"], ["not judged", "Not judged"]]} />
                    <button type="button" className="btn small"
                            onClick={() => downloadCsv("live_predictions.csv", data.rows, ["posted", "review", "actual", "predicted", "probability_positive", "confident", "correct"])}>
                      <Download size={15} /> CSV
                    </button>
                  </div>
                }>
            <div className="table-wrap tall">
              <table className="table">
                <thead><tr><th>Review</th><th>Player clicked</th><th>Model says</th><th className="r">Chance of positive</th><th>Confident</th><th>Result</th><th /></tr></thead>
                <tbody>
                  {rows.map((row, i) => (
                    <tr key={i}>
                      <td className="clip wide">{row.review}</td>
                      <td><Badge sentiment={row.actual} /></td>
                      <td><Badge sentiment={row.predicted} /></td>
                      <td className="r">{pct(row.probability_positive, 1)}</td>
                      <td className={row.confident ? "" : "muted"}>{row.confident === null ? "–" : row.confident ? "yes" : "no"}</td>
                      <td className="nowrap">
                        <span className={`result result-${result(row).replace(" ", "-")}`}>
                          {row.correct === true && <Check size={14} />}{row.correct === false && <XIcon size={14} />} {result(row)}
                        </span>
                      </td>
                      <td><button type="button" className="icon-btn" title="Open in Analyze a review" aria-label="Open in Analyze a review"
                                  onClick={() => onAnalyze(row.review)}><Wand2 size={15} /></button></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      )}
    </>
  );
}
