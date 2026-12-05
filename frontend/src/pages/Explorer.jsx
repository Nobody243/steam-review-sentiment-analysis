import { Fragment, useEffect, useState } from "react";
import { ChevronDown, ChevronRight, Download, Search, Wand2, X } from "lucide-react";
import { api, num } from "../api.js";
import { useDebounced, useLoad } from "../hooks.js";
import { Badge, Card, Empty, ErrorBox, Field, Pagination, Spinner } from "../ui.jsx";
import { FilterBar, emptyFilters } from "../filters.jsx";

const LENGTHS = {
  any: ["Any length", null, null],
  one: ["1 word", null, 1],
  short: ["2 to 10 words", 2, 10],
  medium: ["11 to 50 words", 11, 50],
  long: ["51 to 200 words", 51, 200],
  essay: ["Over 200 words", 201, null],
};
const SORTS = { newest: "Newest first", oldest: "Oldest first", longest: "Longest first", shortest: "Shortest first", most_played: "Most hours played" };
const PAGE_SIZE = 25;

export default function Explorer({ meta, onAnalyze }) {
  const [filters, setFilters] = useState(() => emptyFilters(meta));
  const [text, setText] = useState("");
  const [length, setLength] = useState("any");
  const [sort, setSort] = useState("newest");
  const [page, setPage] = useState(1);
  const [open, setOpen] = useState(null);
  const query = useDebounced(text.trim(), 350);

  const key = JSON.stringify([filters, query, length, sort]);
  useEffect(() => { setPage(1); setOpen(null); }, [key]);

  const [, minWords, maxWords] = LENGTHS[length];
  const { data, error, loading } = useLoad(
    () => api.reviews(filters, { q: query, min_words: minWords, max_words: maxWords, sort, page, page_size: PAGE_SIZE }),
    [key, page]
  );

  return (
    <>
      <div className="searchbar card">
        <Search size={18} />
        <input type="search" value={text} onChange={(e) => setText(e.target.value)} aria-label="Search review text"
               placeholder="Search the review text, e.g. refund, not worth, masterpiece…" />
        {text && <button type="button" className="icon-btn" aria-label="Clear search" onClick={() => setText("")}><X size={16} /></button>}
      </div>
      <FilterBar meta={meta} filters={filters} onChange={setFilters}>
        <Field label="Length">
          <select value={length} onChange={(e) => setLength(e.target.value)}>
            {Object.entries(LENGTHS).map(([id, [label]]) => <option key={id} value={id}>{label}</option>)}
          </select>
        </Field>
        <Field label="Sort by">
          <select value={sort} onChange={(e) => setSort(e.target.value)}>
            {Object.entries(SORTS).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
          </select>
        </Field>
      </FilterBar>

      {error && <ErrorBox message={error} />}
      {!data && loading && <Spinner label="Searching" />}
      {data && (
        <Card title={`${data.total.toLocaleString()} review${data.total === 1 ? "" : "s"} found`}
              subtitle={query ? `containing “${query}”` : "Click a row to read the full review"} className={loading ? "dim" : ""}
              action={data.total > 0 && (
                <a className="btn small" download="steam_reviews.csv"
                   href={api.reviewsCsvUrl(filters, { q: query, min_words: minWords, max_words: maxWords, sort })}>
                  <Download size={15} /> Download CSV
                </a>
              )}>
          {data.total === 0 ? <Empty>Nothing matches. Try fewer words or wider filters.</Empty> : (
            <>
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr><th aria-label="Expand" /><th>Game</th><th>Sentiment</th><th>Review</th><th className="r">Words</th><th className="r">Hours</th><th>Posted</th></tr>
                  </thead>
                  <tbody>
                    {data.rows.map((row) => {
                      const isOpen = open === row.review_id;
                      return (
                        <Fragment key={row.review_id}>
                          <tr className={`clickable ${isOpen ? "open" : ""}`} onClick={() => setOpen(isOpen ? null : row.review_id)}>
                            <td>{isOpen ? <ChevronDown size={16} /> : <ChevronRight size={16} />}</td>
                            <td className="nowrap">{row.game_short}</td>
                            <td><Badge sentiment={row.sentiment} /></td>
                            <td className="clip">{row.review}</td>
                            <td className="r">{num(row.n_words)}</td>
                            <td className="r">{num(row.playtime_at_review_h)}</td>
                            <td className="nowrap">{String(row.created_at).slice(0, 10)}</td>
                          </tr>
                          {isOpen && (
                            <tr className="detail">
                              <td />
                              <td colSpan={6}>
                                <p className="full-review">{row.review}</p>
                                <button type="button" className="btn small" onClick={() => onAnalyze(row.review)}>
                                  <Wand2 size={15} /> Run the model on this review
                                </button>
                              </td>
                            </tr>
                          )}
                        </Fragment>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <Pagination page={page} pageSize={PAGE_SIZE} total={data.total} onChange={setPage} />
            </>
          )}
        </Card>
      )}
    </>
  );
}
