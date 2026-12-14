import { useState } from "react";
import { ThumbsUp, BarChart3, Gauge as GaugeIcon, LayoutDashboard, ListChecks, MessageSquareText, Radio, Search, Workflow } from "lucide-react";
import { api, pct } from "./api.js";
import { useLoad } from "./hooks.js";
import { ErrorBox, Spinner } from "./ui.jsx";
import Overview from "./pages/Overview.jsx";
import Explorer from "./pages/Explorer.jsx";
import Analyze from "./pages/Analyze.jsx";
import Batch from "./pages/Batch.jsx";
import Live from "./pages/Live.jsx";
import Model from "./pages/Model.jsx";
import Pipeline from "./pages/Pipeline.jsx";

const PAGES = [
  { id: "overview", label: "Overview", icon: LayoutDashboard, title: "Overview", blurb: "What the 34,817 reviews look like, with filters." },
  { id: "explorer", label: "Data explorer", icon: Search, title: "Data explorer", blurb: "Search and filter every review in the dataset." },
  { id: "pipeline", label: "Preprocessing", icon: Workflow, title: "Preprocessing pipeline", blurb: "Follow one review through every cleaning step, then into the model." },
  { id: "analyze", label: "Analyze a review", icon: MessageSquareText, title: "Analyze a review", blurb: "Type a review and see what the model predicts, and why." },
  { id: "batch", label: "Batch analysis", icon: ListChecks, title: "Batch analysis", blurb: "Run the model on many reviews at once." },
  { id: "live", label: "Live from Steam", icon: Radio, title: "Live from Steam", blurb: "The newest reviews on Steam right now, judged by the model." },
  { id: "model", label: "Model performance", icon: BarChart3, title: "Model performance", blurb: "How well the model does, and what it has learned." },
];

export default function App() {
  // The page is kept in the address (#model, #explorer...) so a page can be linked or reloaded
  const fromHash = () => (PAGES.some((p) => p.id === window.location.hash.slice(1)) ? window.location.hash.slice(1) : "overview");
  const [page, setPageState] = useState(fromHash);
  const setPage = (id) => { window.location.hash = id; setPageState(id); };
  const [analyzeText, setAnalyzeText] = useState(() => new URLSearchParams(window.location.search).get("review") || "");
  const meta = useLoad(() => api.meta(), []);
  const current = PAGES.find((p) => p.id === page);

  const openInAnalyze = (text) => { setAnalyzeText(text); setPage("analyze"); };

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark"><ThumbsUp size={20} /></div>
          <div>
            <p className="brand-name">Steam Reviews</p>
            <p className="brand-sub">Sentiment analysis</p>
          </div>
        </div>
        <nav aria-label="Pages">
          {PAGES.map(({ id, label, icon: Icon }) => (
            <button key={id} type="button" className={`nav ${page === id ? "on" : ""}`}
                    aria-current={page === id ? "page" : undefined} onClick={() => setPage(id)}>
              <Icon size={18} /> <span>{label}</span>
            </button>
          ))}
        </nav>
        {meta.data && (
          <div className="side-card">
            <p className="side-title"><GaugeIcon size={15} /> Model on unseen reviews</p>
            {[["Accuracy", "accuracy"], ["Precision", "precision"], ["Recall", "recall"], ["F1-score", "F1"]].map(([name, key]) => (
              <p key={key} className="side-row"><span>{name}</span><b>{pct(meta.data.model.test_metrics[key], 1)}</b></p>
            ))}
            {meta.data.model.confident && (
              <p className="side-row"><span>Accuracy when sure</span><b>{pct(meta.data.model.confident.accuracy, 1)}</b></p>
            )}
          </div>
        )}
        <p className="side-foot">CSC487 Introduction to Data Science<br />Bahria University · Semester project</p>
      </aside>

      <main className="main">
        <header className="page-head">
          <h1>{current.title}</h1>
          <p>{current.blurb}</p>
        </header>
        {meta.loading && <Spinner label="Loading the model and data" />}
        {meta.error && <ErrorBox message={meta.error} />}
        {meta.data && (
          <>
            {page === "overview" && <Overview meta={meta.data} />}
            {page === "explorer" && <Explorer meta={meta.data} onAnalyze={openInAnalyze} />}
            {page === "pipeline" && <Pipeline />}
            {page === "analyze" && <Analyze initialText={analyzeText} />}
            {page === "batch" && <Batch />}
            {page === "live" && <Live meta={meta.data} onAnalyze={openInAnalyze} />}
            {page === "model" && <Model />}
          </>
        )}
      </main>
    </div>
  );
}
