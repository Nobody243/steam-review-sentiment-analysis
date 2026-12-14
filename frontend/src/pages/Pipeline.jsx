import { Fragment, useEffect, useState } from "react";
import { ArrowDown, ArrowRight, ChevronRight, RotateCcw, ThumbsDown, ThumbsUp, Wand2 } from "lucide-react";
import { api, pct } from "../api.js";
import { Card, ErrorBox, Spinner } from "../ui.jsx";

// One box per cleaning step, in the order text_preprocessing.clean_tokens() runs them.
const STEPS = {
  raw: { name: "Raw review", short: "Raw", what: "The review exactly as it was written on Steam.", tool: "Steam API" },
  markup: { name: "Remove tags and links", short: "Tags & links", what: "Steam formatting tags such as [h1] and [b], and web links, say nothing about opinion.", tool: "Regular expressions (re)" },
  lower: { name: "Lowercase", short: "Lowercase", what: "GOOD, Good and good become the same word.", tool: "str.lower()" },
  contractions: { name: "Expand contractions", short: "Contractions", what: "doesn't becomes does not, so the word “not” survives on its own.", tool: "Regular expressions (re)" },
  numerals: { name: "Handle numerals", short: "Numerals", what: "Scores like 3/10 become scorelow, scoremid or scorehigh. Other numbers are dropped.", tool: "Regular expressions (re)" },
  letters: { name: "Letters only, shorten repeats", short: "Letters only", what: "Punctuation, emoji and symbols are removed, and stretched words shrink: sooooo becomes soo.", tool: "Regular expressions (re)" },
  stopwords: { name: "Remove stop words", short: "Stop words", what: "Very common words (it, but, the) are dropped. Negations such as not, no and never are kept.", tool: "NLTK stop-word list" },
  lemmatise: { name: "Lemmatise", short: "Lemmatise", what: "Each word goes to its dictionary form: crashes becomes crash, minutes becomes minute.", tool: "NLTK WordNet lemmatizer" },
};

const EXAMPLE = "[h1]SOOOO good[/h1] but it DOESN'T work!! Crashes every 5 minutes, 3/10 http://x.com";
const EXAMPLES = [
  ["Report example", EXAMPLE],
  ["Happy player", "Absolutely LOVED it!!! The story is a masterpiece and I can't stop playing. 10/10"],
  ["Angry player", "[b]Do NOT buy.[/b] Crashes every ten minutes, wasted 20 hours. Refunded. https://store.steampowered.com"],
];

// Word-level difference between two texts (longest common subsequence).
function wordDiff(before, after) {
  const a = before.split(/\s+/).filter(Boolean);
  const b = after.split(/\s+/).filter(Boolean);
  const table = Array.from({ length: a.length + 1 }, () => new Array(b.length + 1).fill(0));
  for (let i = a.length - 1; i >= 0; i--)
    for (let j = b.length - 1; j >= 0; j--)
      table[i][j] = a[i] === b[j] ? table[i + 1][j + 1] + 1 : Math.max(table[i + 1][j], table[i][j + 1]);
  const out = [];
  let i = 0, j = 0;
  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) { out.push({ word: b[j], kind: "same" }); i++; j++; }
    else if (table[i + 1][j] >= table[i][j + 1]) out.push({ word: a[i++], kind: "del" });
    else out.push({ word: b[j++], kind: "add" });
  }
  while (i < a.length) out.push({ word: a[i++], kind: "del" });
  while (j < b.length) out.push({ word: b[j++], kind: "add" });
  return out;
}

function DiffText({ before, after }) {
  if (before === null) return <p className="pipe-text">{after || <span className="muted">(empty)</span>}</p>;
  const parts = wordDiff(before, after);
  return (
    <p className="pipe-text">
      {parts.map((p, k) => (
        <Fragment key={k}>
          <span className={p.kind === "same" ? "" : `w-${p.kind}`}>{p.word}</span>{" "}
        </Fragment>
      ))}
      {!after && <span className="muted">(nothing left)</span>}
    </p>
  );
}

export default function Pipeline() {
  const [text, setText] = useState(EXAMPLE);
  const [state, setState] = useState({ data: null, error: null, loading: false });
  const [shown, setShown] = useState(99);   // how many boxes are revealed, for stepping through in a presentation

  const run = (review, stepMode = false) => {
    if (!review.trim()) return;
    setState((s) => ({ ...s, loading: true, error: null }));
    api.preprocess(review)
      .then((data) => { setState({ data, error: null, loading: false }); setShown(stepMode ? 1 : 99); })
      .catch((error) => setState({ data: null, error: error.message, loading: false }));
  };

  useEffect(() => { run(EXAMPLE); /* eslint-disable-next-line */ }, []);

  const { data, error, loading } = state;
  const steps = data ? data.steps : [];
  const total = steps.length + 2;            // cleaning steps + TF-IDF + prediction
  const visible = Math.min(shown, total);
  const pred = data && data.prediction;
  const known = pred && pred.sentiment !== "unknown";
  const positive = known && pred.sentiment === "positive";

  useEffect(() => {
    if (visible > 1 && visible < total) document.getElementById(`pipe-${visible - 1}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
  }, [visible, total]);

  return (
    <div className="stack">
      <Card title="Review to clean">
        <textarea value={text} onChange={(e) => setText(e.target.value)} rows={3} aria-label="Review text"
                  onKeyDown={(e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) run(text); }} />
        <div className="row between">
          <div className="chips">
            {EXAMPLES.map(([name, example]) => (
              <button key={name} type="button" className="chip" onClick={() => { setText(example); run(example); }}>{name}</button>
            ))}
          </div>
          <div className="row">
            <button type="button" className="btn" onClick={() => run(text, true)} disabled={loading || !text.trim()}>
              <ChevronRight size={16} /> Step through
            </button>
            <button type="button" className="btn primary" onClick={() => run(text)} disabled={loading || !text.trim()}>
              <Wand2 size={16} /> Run all steps
            </button>
          </div>
        </div>
      </Card>

      {/* The whole pipeline at a glance; boxes light up as they are revealed. */}
      <div className="pipe-strip" aria-label="Pipeline overview">
        {[...Object.values(STEPS).map((s) => s.short), "TF-IDF", "Prediction"].map((label, k, all) => (
          <Fragment key={label}>
            <button type="button" className={`pipe-chip ${data && k < visible ? "on" : ""} ${k >= Object.keys(STEPS).length ? "model" : ""}`}
                    onClick={() => data && setShown(k + 1)} title="Show the pipeline up to this step">
              <span className="pipe-num">{k + 1}</span>{label}
            </button>
            {k < all.length - 1 && <ArrowRight size={14} className="pipe-arrow" />}
          </Fragment>
        ))}
      </div>

      {error && <ErrorBox message={error} />}
      {loading && !data && <Spinner label="Cleaning the review" />}

      {data && (
        <div className={`pipe-flow ${loading ? "dim" : ""}`}>
          {steps.slice(0, visible).map((step, k) => {
            const info = STEPS[step.id];
            return (
              <Fragment key={step.id}>
                {k > 0 && <div className="pipe-link"><ArrowDown size={18} /></div>}
                <div className="pipe-node" id={`pipe-${k}`}>
                  <div className="pipe-side">
                    <span className="pipe-badge">{k + 1}</span>
                  </div>
                  <div className="pipe-body">
                    <div className="pipe-head">
                      <h3>{info.name}</h3>
                      <span className="pipe-tool">{info.tool}</span>
                    </div>
                    <p className="muted">{info.what}</p>
                    <DiffText before={k === 0 ? null : steps[k - 1].text} after={step.text} />
                    {step.removed && step.removed.length > 0 && (
                      <p className="pipe-extra">Removed: {step.removed.map((w, i) => <span key={i} className="tok del">{w}</span>)}</p>
                    )}
                    {step.changed && step.changed.length > 0 && (
                      <p className="pipe-extra">Changed: {step.changed.map(([a, b], i) => <span key={i} className="tok">{a} → <b>{b}</b></span>)}</p>
                    )}
                  </div>
                </div>
              </Fragment>
            );
          })}

          {visible > steps.length && (
            <>
              <div className="pipe-link"><ArrowDown size={18} /></div>
              <div className="pipe-node model" id={`pipe-${steps.length}`}>
                <div className="pipe-side"><span className="pipe-badge">{steps.length + 1}</span></div>
                <div className="pipe-body">
                  <div className="pipe-head"><h3>TF-IDF: words to numbers</h3><span className="pipe-tool">scikit-learn TfidfVectorizer</span></div>
                  <p className="muted">Each word and word pair gets a weight: high if it is frequent in this review but rare across all reviews.</p>
                  <p className="pipe-extra">Tokens: {steps[steps.length - 1].text.split(" ").filter(Boolean).map((w, i) => <span key={i} className="tok">{w}</span>)}</p>
                </div>
              </div>
            </>
          )}

          {visible > steps.length + 1 && pred && (
            <>
              <div className="pipe-link"><ArrowDown size={18} /></div>
              <div className={`pipe-node result ${known ? (positive ? "pos" : "neg") : ""}`} id={`pipe-${steps.length + 1}`}>
                <div className="pipe-side"><span className="pipe-badge">{steps.length + 2}</span></div>
                <div className="pipe-body">
                  <div className="pipe-head"><h3>Logistic regression: prediction</h3><span className="pipe-tool">scikit-learn LogisticRegression</span></div>
                  {known ? (
                    <>
                      <p className="pipe-verdict">
                        {positive ? <ThumbsUp size={20} /> : <ThumbsDown size={20} />}
                        {positive ? "Positive (recommended)" : "Negative (not recommended)"}
                        <span className="muted pipe-sure">{pct(pred.confidence, 1)} sure</span>
                      </p>
                      {pred.contributions.length > 0 && (
                        <p className="pipe-extra">Strongest words: {pred.contributions.map((c, i) => (
                          <span key={i} className={`tok ${c.contribution > 0 ? "pos" : "neg"}`}>{c.term}</span>
                        ))}</p>
                      )}
                    </>
                  ) : <p className="muted">No word the model knows is left after cleaning, so it does not guess.</p>}
                </div>
              </div>
            </>
          )}

          {visible < total && (
            <div className="row pipe-controls">
              <button type="button" className="btn primary" onClick={() => setShown(visible + 1)}>
                <ChevronRight size={16} /> Next step ({visible + 1} of {total})
              </button>
              <button type="button" className="btn" onClick={() => setShown(99)}>Show all</button>
            </div>
          )}
          {visible >= total && (
            <div className="row pipe-controls">
              <button type="button" className="btn" onClick={() => setShown(1)}><RotateCcw size={15} /> Start over, one step at a time</button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
