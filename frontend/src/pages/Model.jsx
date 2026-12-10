import { CheckCircle2, Crosshair, Scale, Target } from "lucide-react";
import { api, COLORS, pct } from "../api.js";
import { useLoad } from "../hooks.js";
import { Card, ErrorBox, Kpi, Spinner } from "../ui.jsx";
import { HBars, ModelBars, SimpleBars } from "../charts.jsx";

function ConfusionMatrix({ cm }) {
  const total = cm.tn + cm.fp + cm.fn + cm.tp;
  const cell = (label, value, good) => (
    <div className={`cm-cell ${good ? "cm-good" : "cm-bad"}`}>
      <p className="cm-value">{value.toLocaleString()}</p>
      <p className="cm-label">{label}</p>
      <p className="cm-share">{pct(value / total, 1)} of all</p>
    </div>
  );
  return (
    <div className="cm">
      <div />
      <p className="cm-head">Predicted negative</p>
      <p className="cm-head">Predicted positive</p>
      <p className="cm-side">Truly negative</p>
      {cell("true negatives", cm.tn, true)}
      {cell("false positives", cm.fp, false)}
      <p className="cm-side">Truly positive</p>
      {cell("false negatives", cm.fn, false)}
      {cell("true positives", cm.tp, true)}
    </div>
  );
}

export default function Model() {
  const { data, error, loading } = useLoad(() => api.model(), []);
  if (loading) return <Spinner label="Loading the evaluation" />;
  if (error) return <ErrorBox message={error} />;
  const ev = data.evaluation, m = ev.selected_model, info = data.info, sure = ev.confident;

  return (
    <>
      <div className="kpis">
        <Kpi icon={Target} label="Accuracy" value={pct(m.accuracy, 1)} hint="share of all predictions that are right" />
        <Kpi icon={Crosshair} label="Precision" value={pct(m.precision, 1)} hint="of those called positive, truly positive" />
        <Kpi icon={CheckCircle2} label="Recall" value={pct(m.recall, 1)} hint="of truly positive, found by the model" />
        <Kpi icon={Scale} label="F1-score" value={pct(m.f1, 1)} hint="balance of precision and recall" />
      </div>
      <p className="note lead-note">
        Logistic regression on TF-IDF features, trained on 160,125 reviews and measured on all {ev.test_reviews.toLocaleString()} test reviews, which it never saw in training.
        A model that always guesses one class scores 50.5%. The version running in this app was retrained on
        {" "}{info.trained_on_reviews.toLocaleString()} reviews and scores {pct(info.test_metrics.accuracy, 1)} on the same test set ({pct(info.confident.accuracy, 1)} when it is sure).
      </p>

      <Card title="Answering only when it is sure"
            subtitle="Accuracy rises when the model is allowed to leave unsure reviews unanswered">
        <div className="grid two align-start">
          <div>
            <div className="kpis three" style={{ marginBottom: 12 }}>
              <Kpi label="Confidence needed" value={pct(ev.confidence_level)} hint="chosen on validation data" />
              <Kpi label="Reviews answered" value={pct(sure.reviews_answered, 1)} hint="of the test set" />
              <Kpi label="Accuracy on those" value={pct(sure.accuracy, 1)} hint={`F1-score ${pct(sure.f1, 1)}`} />
            </div>
            <p className="note">
              The remaining {pct(1 - sure.reviews_answered, 1)} of reviews still get a prediction in this app, marked as not confident.
              Counting every review, accuracy is {pct(m.accuracy, 1)}.
            </p>
          </div>
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Answer only when at least this sure</th><th className="r">Reviews answered</th><th className="r">Accuracy on those</th></tr></thead>
              <tbody>
                {ev.confidence_curve.map((row) => (
                  <tr key={row.level} className={row.level === ev.confidence_level ? "selected" : ""}>
                    <td>{pct(row.level)}{row.level === 0.5 ? " (answers everything)" : ""}</td>
                    <td className="r">{pct(row.answered, 1)}</td><td className="r">{pct(row.accuracy, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </Card>

      <div className="grid two">
        <Card title="Confusion matrix" subtitle="Where the predictions landed on the test set">
          <ConfusionMatrix cm={ev.confusion_matrix} />
          <p className="note">Both kinds of mistake are about equally common, so the model is not biased towards one class.</p>
        </Card>
        <Card title="Models compared" subtitle="Accuracy on training, validation and test data">
          <ModelBars data={ev.models.map((x) => ({ ...x, model: x.model.replace(" (k = 51)", "") }))} />
          <p className="note">A training bar far above the other two means overfitting. Naive Bayes and the linear SVM were only a check; they are not from the course.</p>
        </Card>
      </div>

      <Card title="All scores on the test set">
        <div className="table-wrap">
          <table className="table">
            <thead><tr><th>Model</th><th className="r">Accuracy</th><th className="r">Precision</th><th className="r">Recall</th><th className="r">F1-score</th><th>Note</th></tr></thead>
            <tbody>
              {ev.models.map((x) => (
                <tr key={x.model} className={x.selected ? "selected" : ""}>
                  <td>{x.model}</td>
                  <td className="r">{pct(x.test, 1)}</td><td className="r">{pct(x.precision, 1)}</td>
                  <td className="r">{pct(x.recall, 1)}</td><td className="r">{pct(x.f1, 1)}</td>
                  <td className="muted">{x.note || (x.selected ? "Selected model" : x.course ? "" : "Extra check, beyond the course")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <div className="grid two">
        <Card title="Accuracy by game" subtitle="Test set">
          <HBars data={ev.accuracy_by_game} labelKey="game" valueKey="accuracy" color={COLORS.positive} name="Accuracy" domain={[0, 1]} height={250} />
        </Card>
        <Card title="Accuracy by review length" subtitle="Words left after cleaning">
          <SimpleBars data={ev.accuracy_by_length} xKey="length" valueKey="accuracy" color={COLORS.positive} name="Accuracy" domain={[0, 1]} />
          <p className="note">Even one-word reviews are judged about as well as long ones.</p>
        </Card>
      </div>

      <div className="grid two">
        <Card title="Strongest positive words" subtitle="Largest weights in the model">
          <HBars data={data.top_positive} labelKey="term" valueKey="weight" color={COLORS.positive} name="Weight" format={(v) => v.toFixed(1)} labelWidth={120} />
        </Card>
        <Card title="Strongest negative words" subtitle="Largest weights in the other direction">
          <HBars data={data.top_negative.map((t) => ({ ...t, weight: Math.abs(t.weight) }))} labelKey="term" valueKey="weight"
                 color={COLORS.negative} name="Weight (negative)" format={(v) => v.toFixed(1)} labelWidth={120} />
        </Card>
      </div>

      <div className="grid two">
        <Card title="How a prediction is made">
          <ol className="steps">
            <li><b>Clean.</b> Lowercase, remove formatting and links, drop stop words but keep negations such as “not”, reduce words to their base form. A second, lightly cleaned copy keeps every word and the “!” and “?” marks.</li>
            <li><b>TF-IDF.</b> Turn both copies into numbers. Rare, telling words get a high weight; words found everywhere get a low one.</li>
            <li><b>Add up.</b> Logistic regression sums the weight of every word and word pair in the review.</li>
            <li><b>Sigmoid.</b> The total becomes a probability between 0 and 1. At 50% or above, the review is called positive. An answer counts as confident when the probability of the chosen class reaches {pct(ev.confidence_level)}.</li>
          </ol>
        </Card>
        <Card title="Limits">
          <ul className="plain">
            <li>Trained on six large games. Words tied to one game may not carry over to others.</li>
            <li>It cannot detect sarcasm: “Great, another crash” may be read as positive.</li>
            <li>Trained on an equal mix of positive and negative reviews, while real Steam reviews are mostly positive.</li>
            <li>About 1% of reviews have a label that contradicts their own text, which caps what any text model can reach.</li>
            <li>English only.</li>
          </ul>
        </Card>
      </div>
    </>
  );
}
