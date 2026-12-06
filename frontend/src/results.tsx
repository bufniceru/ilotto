import { ArrowRight, Copy, History } from "lucide-react"
import { type Comparison, type Feature, type Gain, type PeriodMetrics, type SavedRun, metricNames } from "./bridge"
import { Button } from "./ui"

const brier = (score: number) => score.toFixed(5)
const hits = (score: number) => score.toFixed(3)

function formatGain([difference, lower, upper]: Gain, digits: number) {
  const signed = (value: number) => `${value >= 0 ? "+" : ""}${value.toFixed(digits)}`
  return lower === null || upper === null
    ? signed(difference)
    : `${signed(difference)} (${signed(lower)} to ${signed(upper)})`
}

function Period({ metrics }: { metrics: PeriodMetrics }) {
  return <p className="muted">{metrics.first_date} to {metrics.last_date} · {metrics.date_count} dates · {metrics.draw_count} draws</p>
}

export function ResultsView({ comparison, features, busy, onReuse }: {
  comparison: Comparison
  features: Feature[]
  busy: boolean
  onReuse(): void
}) {
  const holdoutRows = comparison.ranked.flatMap((variant) => variant.holdout ? [{ variant, scores: variant.holdout }] : [])
  const holdout = holdoutRows[0]?.scores
  const study = comparison.study_details
  const formatBrier = study ? (score: number) => score.toFixed(8) : brier
  const featureNames = new Map(features.map(({ id, name }) => [id, name]))
  if (comparison.config.windows) {
    const [shortWindow, longWindow] = comparison.config.windows
    featureNames.set("short_frequency", `${shortWindow}-draw frequency`)
    featureNames.set("long_frequency", `${longWindow}-draw frequency`)
    featureNames.set("study_long_frequency", `Standardized ${longWindow}-draw frequency`)
  }
  const brierLower = comparison.metric === "brier"
  const intervals = holdoutRows.flatMap(({ variant }) => variant.holdout_intervals
    .filter((interval) => ["Brier minus fair", "Hits minus expected uniform"].includes(interval.metric))
    .map((interval) => ({ ...interval, variant: variant.name })))

  return (
    <>
      <header className="page-heading page-heading-actions">
        <div>
          <h1>{study ? "Freshness study results" : "Comparison results"}</h1>
          <p>Historical replay{comparison.synthetic ? " · Synthetic history" : ""} · Seed {comparison.config.seed}</p>
        </div>
        <Button variant="outline" disabled={busy} onClick={onReuse}>
          <Copy /> {study ? "Use this history" : "Reuse groups"}
        </Button>
      </header>

      <section className="winner-panel" aria-label="Development winner">
        <div>
          <span>{study ? "Top variant on development draws" : "Top group on development draws"}</span>
          <strong>{comparison.selected}</strong>
        </div>
        <span className="winner-metric">{metricNames[comparison.metric]}</span>
      </section>

      <section className="panel results-panel" aria-labelledby="development-title">
        <header className="result-heading">
          <h2 id="development-title">Development ranking</h2>
          <Period metrics={comparison.ranked[0].development} />
        </header>
        <div className="table-scroll">
          <table aria-labelledby="development-title">
            <thead><tr><th scope="col">Rank</th><th scope="col">{study ? "Variant" : "Group"}</th><th scope="col">Inputs</th>
              <th scope="col" className={brierLower ? "metric-active" : ""}>Brier ↓</th>
              <th scope="col" className={brierLower ? "" : "metric-active"}>Mean hits ↑</th></tr></thead>
            <tbody>{comparison.ranked.map((variant, index) => (
              <tr key={variant.name} className={index === 0 ? "selected-result" : ""}>
                <td>{index + 1}</td><th scope="row">{variant.name}</th>
                <td>{variant.feature_ids.map((id) => featureNames.get(id) ?? id).join(", ")}</td>
                <td>{formatBrier(variant.development.brier)}</td><td>{hits(variant.development.mean_hits)}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      </section>

      {holdout && <section className="panel results-panel" aria-labelledby="holdout-title">
        <header className="result-heading">
          <h2 id="holdout-title">{study ? "Diagnostic holdout results" : "Holdout results"}</h2>
          <Period metrics={holdout} />
        </header>
        <div className="table-scroll">
          <table aria-labelledby="holdout-title">
            <thead><tr><th scope="col">{study ? "Variant or baseline" : "Group or baseline"}</th><th scope="col">Brier ↓</th><th scope="col">Mean hits ↑</th></tr></thead>
            <tbody>
              {holdoutRows.map(({ variant, scores }) => (
                <tr key={variant.name}><th scope="row">{variant.name}</th><td>{formatBrier(scores.brier)}</td><td>{hits(scores.mean_hits)}</td></tr>
              ))}
              <tr className="baseline-row"><th scope="row">Fair draw reference</th><td>{formatBrier(comparison.fair_brier)}</td><td>{hits(comparison.fair_hits)}</td></tr>
              <tr className="baseline-row"><th scope="row">Sampled uniform tickets</th><td>—</td><td>{hits(holdout.uniform_mean_hits)}</td></tr>
            </tbody>
          </table>
        </div>
        {holdoutRows.length < comparison.ranked.length &&
          <p className="result-note">This saved comparison scored {holdoutRows.length} of {comparison.ranked.length} groups on the holdout.</p>}
        <p className="result-note">Brier measures squared error against the observed hits for all 49 numbers. The fair baseline assigns each number 6/49. A fair six-number ticket averages 36/49 matches per draw.</p>
        {intervals.length > 0 && <details className="intervals" open>
          <summary>Paired 95% intervals against the fair references</summary>
          <p className="muted">Differences shown as model minus fair, using blocks of {holdoutRows[0].variant.interval_block_dates} draw dates.</p>
          <div className="table-scroll">
            <table aria-label="Paired holdout intervals">
              <thead><tr><th scope="col">{study ? "Variant" : "Group"}</th><th scope="col">Metric</th><th scope="col">Difference</th><th scope="col">95% interval</th></tr></thead>
              <tbody>{intervals.map((interval) => {
                const isBrier = interval.metric.startsWith("Brier")
                const format = isBrier ? formatBrier : hits
                return <tr key={`${interval.variant}-${interval.metric}`}>
                  <th scope="row">{interval.variant}</th><td>{isBrier ? "Brier" : "Mean hits"}</td>
                  <td>{format(interval.difference)}</td><td>{format(interval.lower)} to {format(interval.upper)}</td>
                </tr>
              })}</tbody>
            </table>
          </div>
        </details>}
      </section>}

      {study && <section className="panel results-panel" aria-labelledby="matched-title">
        <header className="result-heading">
          <h2 id="matched-title">Diagnostic holdout gains over the current encoding</h2>
          <p className="muted">Positive values favor the variant. Parentheses show paired 95% intervals using {study.block_dates}-date blocks.</p>
        </header>
        <div className="table-scroll">
          <table aria-labelledby="matched-title">
            <thead><tr><th scope="col">Variant</th><th scope="col">Matched control</th><th scope="col">Mean hits gain</th><th scope="col">Brier gain</th></tr></thead>
            <tbody>{Object.entries(study.matched_gains).map(([name, { control, gains }]) => (
              <tr key={name}>
                <th scope="row">{name}</th><td>{control}</td>
                <td>{formatGain(gains.mean_hits, 3)}</td><td>{formatGain(gains.brier, 8)}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      </section>}

      <footer className="result-footer"><code>{comparison.run_id}</code><span>{comparison.replay_seconds.toFixed(1)} s replay</span></footer>
    </>
  )
}

export function SavedView({ runs, pending, onOpen }: { runs: SavedRun[]; pending: boolean; onOpen(runId: string): void }) {
  return (
    <>
      <header className="page-heading"><h1>Saved comparisons</h1></header>
      <section className="panel saved-panel" aria-label="Completed comparisons">
        {!runs.length && <div className="empty-state">
          <History size={22} />
          <p>{pending ? "Loading comparisons…" : "Completed comparisons appear here."}</p>
        </div>}
        {runs.map((run) => (
          <button type="button" className="saved-row" key={run.run_id} disabled={pending} onClick={() => onOpen(run.run_id)}>
            <div>
              <strong>{run.selected}</strong>
              <span>{run.study ? "Freshness study" : metricNames[run.metric]} · {run.first_draw} to {run.last_draw}{run.synthetic ? " · Synthetic history" : ""}</span>
              <code>{run.run_id}</code>
            </div>
            <ArrowRight size={17} aria-hidden="true" />
          </button>
        ))}
      </section>
    </>
  )
}
