import { useEffect, useState } from "react";
import { HelpCircle, ThumbsDown, ThumbsUp, Wand2 } from "lucide-react";
import { api, pct } from "../api.js";
import { Card, Empty, ErrorBox, Gauge, Spinner } from "../ui.jsx";
import { Diverging } from "../charts.jsx";

const EXAMPLES = [
  ["Happy player", "Absolutely loved it, the story is a masterpiece and I can't stop playing!"],
  ["Angry player", "Crashes every ten minutes. Refunded. Do NOT buy this broken mess."],
  ["Mixed feelings", "It's not bad, but it's not good either."],
  ["Gamer slang", "gg peak game 10/10"],
  ["Sarcasm", "Great, another update that breaks everything. Love it."],
];

export default function Analyze({ initialText }) {
  const [text, setText] = useState(initialText || "");
  const [state, setState] = useState({ result: null, error: null, loading: false });

  const run = (review) => {
    if (!review.trim()) { setState({ result: null, error: null, loading: false }); return; }
    setState((s) => ({ ...s, loading: true, error: null }));
    api.predict(review)
      .then((result) => setState({ result, error: null, loading: false }))
      .catch((error) => setState({ result: null, error: error.message, loading: false }));
  };

  useEffect(() => { if (initialText) run(initialText); /* eslint-disable-next-line */ }, [initialText]);

  const { result, error, loading } = state;
  const known = result && result.sentiment !== "unknown";
  const positive = known && result.sentiment === "positive";
  const sure = known && result.confident;

  return (
    <div className="grid two align-start">
      <div className="stack">
        <Card title="Review text">
          <textarea value={text} onChange={(e) => setText(e.target.value)} rows={7} aria-label="Review text"
                    placeholder="e.g. Great story but the game crashes all the time…"
                    onKeyDown={(e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) run(text); }} />
          <div className="row between">
            <span className="muted">{text.trim() ? `${text.trim().split(/\s+/).length} words` : "Ctrl + Enter to run"}</span>
            <button type="button" className="btn primary" onClick={() => run(text)} disabled={loading || !text.trim()}>
              <Wand2 size={16} /> Predict sentiment
            </button>
          </div>
          <p className="label-sm">Try an example</p>
          <div className="chips">
            {EXAMPLES.map(([name, example]) => (
              <button key={name} type="button" className="chip" onClick={() => { setText(example); run(example); }}>{name}</button>
            ))}
          </div>
        </Card>

        {known && (
          <Card title="What the model actually read" subtitle="The review after cleaning">
            <p className="cleaned">{result.cleaned}</p>
            <p className="note">Lowercased, stop words removed (but “not” and “no” kept), words reduced to their base form, and scores such as 9/10 replaced with a token.</p>
          </Card>
        )}
      </div>

      <div className="stack">
        {error && <ErrorBox message={error} />}
        {loading && !result && <Spinner label="Reading the review" />}
        {!result && !loading && !error && <Card><Empty>Type a review or pick an example to see the prediction.</Empty></Card>}

        {result && !known && (
          <Card>
            <div className="verdict verdict-unknown">
              <HelpCircle size={26} />
              <div><p className="verdict-title">Could not judge</p>
                <p>After cleaning, this text has no word the model knows (only symbols, numbers, or another language), so it is not guessed.</p></div>
            </div>
          </Card>
        )}

        {known && (
          <>
            <Card className={loading ? "dim" : ""}>
              <div className={`verdict ${positive ? "verdict-positive" : "verdict-negative"}`}>
                {positive ? <ThumbsUp size={26} /> : <ThumbsDown size={26} />}
                <div>
                  <p className="verdict-title">{positive ? "Positive: recommended" : "Negative: not recommended"}</p>
                  <p>{sure ? `The model is ${pct(result.confidence)} sure, above its ${pct(result.confidence_level)} bar for a confident answer.`
                           : `The model is only ${pct(result.confidence)} sure, below its ${pct(result.confidence_level)} bar. Treat this as a guess.`}</p>
                </div>
              </div>
              <div className="gauge-row">
                <Gauge value={result.probability_positive} />
                <div className="mini-stats">
                  <div><p className="kpi-label">Chance of positive</p><p className="kpi-value">{pct(result.probability_positive, 1)}</p></div>
                  <div><p className="kpi-label">Confidence</p><p className="kpi-value">{pct(result.confidence, 1)}</p></div>
                  <div><p className="kpi-label">Confident answer</p><p className="kpi-value">{sure ? "Yes" : "No"}</p></div>
                </div>
              </div>
            </Card>
            <Card title="Why the model said this" subtitle="Words and word pairs from the review, strongest first">
              <Diverging data={result.contributions} labelKey="term" valueKey="contribution" />
              <p className="note">Blue bars pushed the prediction towards positive, orange bars towards negative. The longer the bar, the stronger the push.</p>
            </Card>
          </>
        )}
      </div>
    </div>
  );
}
