import { FolderOpen, Play, Plus, Trash2 } from "lucide-react"
import { type Dataset, type Metric, type Setup, type Variant, metricNames } from "./bridge"
import { Button, Checkbox, Input } from "./ui"

export type Draft = Variant & { key: number }
export type Selection = number | null

function variantProblem(variants: Draft[]): string | null {
  if (!variants.length) return "Add a group to run a comparison."
  const names = new Set<string>()
  for (const variant of variants) {
    const name = variant.name.trim().toLowerCase()
    if (!name) return "Give every group a name."
    if (names.has(name)) return "Use a unique name for every group."
    if (!variant.feature_ids.length) return `Select at least one input for ${variant.name}.`
    names.add(name)
  }
  return null
}

export function SetupView({ setup, history, variants, active, metric, busy, pending, onChooseHistory,
  onSelect, onAdd, onRemove, onRename, onToggle, onMetric, onStart }: {
  setup: Setup
  history: Dataset | null
  variants: Draft[]
  active: Selection
  metric: Metric
  busy: boolean
  pending: boolean
  onChooseHistory(): void
  onSelect(selection: number): void
  onAdd(): void
  onRemove(): void
  onRename(name: string): void
  onToggle(feature: string, checked: boolean): void
  onMetric(metric: Metric): void
  onStart(): void
}) {
  const variant = variants.find((candidate) => candidate.key === active)
  const width = (input: Variant) => setup.features.reduce(
    (total, feature) => total + (input.feature_ids.includes(feature.id) ? feature.width : 0), 0,
  )
  const inputGroups = new Map<string, Draft[]>()
  for (const group of variants) {
    for (const featureId of group.feature_ids) {
      const groups = inputGroups.get(featureId) ?? []
      groups.push(group)
      inputGroups.set(featureId, groups)
    }
  }
  const conflict = setup.features.find((feature) => (inputGroups.get(feature.id)?.length ?? 0) > 1)
  const problem = conflict
    ? `${conflict.name} is selected in multiple groups. Keep it in one group.`
    : variantProblem(variants)
  const runSummary = variants.length === 1
    ? "One group will be scored on development and holdout."
    : `${variants.length} groups will be scored on development and holdout.`

  return (
    <>
      <header className="page-heading">
        <h1>Feature comparison</h1>
        <p>Assign each input to one group. Each group trains its own LSTM.</p>
      </header>

      <div className="setup-grid">
        <div className="setup-sidebar">
          <section className="panel sidebar-panel" aria-labelledby="history-title">
            <h2 id="history-title">Verified draw history</h2>
            {history ? (
              <div className="dataset-summary">
                <strong>{history.filename}</strong>
                <span>{history.draw_count.toLocaleString()} draws · {history.first_draw} to {history.last_draw}</span>
                {history.synthetic && <span className="synthetic-label">Synthetic history</span>}
                <code title={history.sha256}>SHA-256 {history.sha256.slice(0, 12)}</code>
              </div>
            ) : <p className="muted">Choose your verified history JSON or YAML snapshot.</p>}
            <Button variant="outline" disabled={busy || pending} onClick={onChooseHistory}>
              <FolderOpen /> {history ? "Change history" : "Choose history"}
            </Button>
          </section>

          <section className="panel sidebar-panel" aria-labelledby="variants-title">
            <div className="section-heading">
              <h2 id="variants-title">Input groups</h2>
              <Button variant="outline" onClick={onAdd} disabled={busy}><Plus /> Add group</Button>
            </div>
            <ul className="variant-list" aria-label="Input groups">
              {variants.map((item) => (
                <li key={item.key}>
                  <button type="button" className="variant-row" aria-pressed={item.key === active}
                    onClick={() => onSelect(item.key)}>
                    <span>{item.name.trim() || "Untitled group"}</span>
                    <span className="width-label">{width(item)} inputs</span>
                  </button>
                </li>
              ))}
            </ul>
            {variant && (
              <div className="variant-actions">
                <label className="name-field">
                  <span>Group name</span>
                  <Input value={variant.name} disabled={busy} onChange={(event) => onRename(event.target.value)} />
                </label>
                <Button variant="ghost" size="icon" title="Remove group" aria-label="Remove group"
                  disabled={busy} onClick={onRemove}><Trash2 /></Button>
              </div>
            )}
          </section>
        </div>

        <section className="panel catalog-panel" aria-labelledby="catalog-title">
          <header className="catalog-heading">
            <div>
              <h2 id="catalog-title">LSTM inputs</h2>
              <p>{variant ? variant.name.trim() || "Untitled group" : "Add a group to choose inputs."}</p>
            </div>
            {variant && <span className="catalog-width"><strong>{width(variant)}</strong> inputs per draw</span>}
          </header>
          <ul className="feature-list">
            {setup.features.map((feature) => {
              const checked = variant?.feature_ids.includes(feature.id) ?? false
              const otherGroup = inputGroups.get(feature.id)?.find((group) => group.key !== active)
              const descriptions = [`formula-${feature.id}`, `description-${feature.id}`]
              if (otherGroup) descriptions.push(`owner-${feature.id}`)
              return (
                <li className="feature-row" data-checked={checked} key={feature.id}>
                  <Checkbox key={`${active}-${feature.id}`} id={`check-${feature.id}`} checked={checked}
                    disabled={busy || !variant || Boolean(otherGroup && !checked)}
                    aria-labelledby={`label-${feature.id}`} aria-describedby={descriptions.join(" ")}
                    onCheckedChange={(value) => onToggle(feature.id, value === true)} />
                  <label htmlFor={`check-${feature.id}`} className="feature-text">
                    <span id={`label-${feature.id}`} className="feature-name">{feature.name}</span>
                    <code id={`formula-${feature.id}`}>{feature.formula}</code>
                    <span id={`description-${feature.id}`} className="feature-description">{feature.description}</span>
                    {otherGroup && <span id={`owner-${feature.id}`} className="feature-owner">
                      {checked ? "Also used by" : "Used by"} {otherGroup.name.trim() || "Untitled group"}
                    </span>}
                  </label>
                  <span className="feature-width" aria-label={`${feature.width} inputs`}>{feature.width}</span>
                </li>
              )
            })}
          </ul>
        </section>
      </div>

      <section className="panel run-panel" aria-label="Run settings">
        <div className="ranking-field">
          <label htmlFor="ranking-metric">Rank groups by</label>
          <select id="ranking-metric" value={metric} disabled={busy} onChange={(event) => onMetric(event.target.value as Metric)}>
            {Object.entries(metricNames).map(([id, name]) => <option key={id} value={id}>{name}</option>)}
          </select>
        </div>
        <p className={problem ? "validation-note" : "muted run-summary"} aria-live="polite">
          {problem ?? runSummary}
        </p>
        <Button className="run-button" disabled={!history || Boolean(problem) || busy || pending} onClick={onStart}>
          <Play /> Run comparison
        </Button>
      </section>
    </>
  )
}
