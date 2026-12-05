import { useState } from "react";
import { Clock, FileText, MessagesSquare, ThumbsUp } from "lucide-react";
import { api, COLORS, num, pct } from "../api.js";
import { useLoad } from "../hooks.js";
import { Card, Empty, ErrorBox, Kpi, Spinner } from "../ui.jsx";
import { HBars, SentimentBars, SimpleBars, YearArea, pivotSentiment } from "../charts.jsx";
import { FilterBar, emptyFilters } from "../filters.jsx";

const LENGTHS = ["1 word", "2-3", "4-10", "11-30", "31-100", "100+"];

export default function Overview({ meta }) {
  const [filters, setFilters] = useState(() => emptyFilters(meta));
  const { data, error, loading } = useLoad(() => api.overview(filters), [JSON.stringify(filters)]);
  const both = filters.sentiment === "all";

  return (
    <>
      <FilterBar meta={meta} filters={filters} onChange={setFilters} />
      {error && <ErrorBox message={error} />}
      {!data && loading && <Spinner label="Crunching the reviews" />}
      {data && data.kpis.reviews === 0 && <Empty>No reviews match these filters. Select at least one game.</Empty>}
      {data && data.kpis.reviews > 0 && (
        <div className={loading ? "dim" : ""}>
          <div className="kpis">
            <Kpi icon={MessagesSquare} label="Reviews" value={num(data.kpis.reviews)} hint={`${data.kpis.games} game${data.kpis.games === 1 ? "" : "s"}`} />
            <Kpi icon={ThumbsUp} label="Positive" value={pct(data.kpis.positive_share)} hint="balanced on purpose" />
            <Kpi icon={FileText} label="Median review length" value={`${num(data.kpis.median_words)} words`} tone="orange" />
            <Kpi icon={Clock} label="Median hours played" value={`${num(data.kpis.median_hours)} h`} tone="orange" hint="when the review was written" />
          </div>

          <div className="grid two">
            <Card title="How the games are rated on Steam" subtitle="Positive share of all reviews on Steam, not just our sample">
              <HBars data={data.steam_ratings} labelKey="game_short" valueKey="positive_share" color={COLORS.positive}
                     name="Positive on Steam" domain={[0, 1]} height={250} />
            </Card>
            <Card title="Reviews collected per year" subtitle="Each game is sampled evenly from its release onward">
              <YearArea data={pivotSentiment(data.by_year, "review_year", "reviews").map((r) => ({ ...r, year: r.review_year }))} />
            </Card>
          </div>

          <div className="grid two">
            <Card title="Negative reviews are longer" subtitle="Share of each sentiment's reviews, by number of words">
              {both ? <SentimentBars data={pivotSentiment(data.length_buckets, "length", "share", LENGTHS)} xKey="length" />
                    : <Empty>Choose “All” under Sentiment to compare the two.</Empty>}
            </Card>
            <Card title="Typical review length by game" subtitle="Median number of words">
              <SentimentBars data={pivotSentiment(data.median_words, "game_short", "median_words", meta.games)} xKey="game_short"
                             format={(v) => num(v)} />
            </Card>
          </div>

          <div className="grid two">
            <Card title="Words positive reviews use" subtitle="Share of positive reviews containing the word">
              {data.top_terms.some((t) => t.sentiment === "positive")
                ? <HBars data={data.top_terms.filter((t) => t.sentiment === "positive")} labelKey="term" valueKey="share"
                         color={COLORS.positive} name="In positive reviews" labelWidth={90} />
                : <Empty>No positive reviews in this selection.</Empty>}
            </Card>
            <Card title="Words negative reviews use" subtitle="Share of negative reviews containing the word">
              {data.top_terms.some((t) => t.sentiment === "negative")
                ? <HBars data={data.top_terms.filter((t) => t.sentiment === "negative")} labelKey="term" valueKey="share"
                         color={COLORS.negative} name="In negative reviews" labelWidth={90} />
                : <Empty>No negative reviews in this selection.</Empty>}
            </Card>
          </div>

          <div className="grid two">
            <Card title="New players complain most" subtitle="Negative share by hours played when reviewing (four equal groups)">
              {both ? (
                <>
                  <SimpleBars data={data.playtime} xKey="playtime_bin" valueKey="negative_share" color={COLORS.negative}
                              name="Negative" domain={[0, 1]} />
                  <p className="note">low = under 15 hours · medium = 15 to 61 · high = 61 to 192 · very high = over 192</p>
                </>
              ) : <Empty>Choose “All” under Sentiment to see this chart.</Empty>}
            </Card>
            <Card title="Reading these charts">
              <ul className="plain">
                <li><b>Blue is positive, orange is negative</b> on every page.</li>
                <li>Our sample holds about half positive and half negative reviews for every game, so the model cannot score well by always guessing one class.</li>
                <li>The words shown are after cleaning: base forms, with stop words and a few everyday words such as “game” removed. “not” and “no” were kept on purpose.</li>
                <li>Hover over any bar to see the exact figure.</li>
              </ul>
            </Card>
          </div>
        </div>
      )}
    </>
  );
}
