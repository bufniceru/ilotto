export type Metric = "brier" | "ticket_hits"

export const metricNames: Record<Metric, string> = {
  brier: "Probability accuracy (Brier score)",
  ticket_hits: "Ticket hits (mean matches)",
}

export type Feature = {
  id: string
  name: string
  formula: string
  description: string
  width: number
  source_id?: string | null
}

export type Variant = { name: string; feature_ids: string[] }
export type Setup = { features: Feature[]; initial_variant: Variant; full_variant: Variant }
export type Dataset = {
  filename: string
  first_draw: string
  last_draw: string
  draw_count: number
  sha256: string
  synthetic: boolean
}

export type Job = {
  state: "idle" | "running" | "cancelling" | "saving" | "complete" | "failed" | "cancelled"
  progress: {
    phase: "Development" | "Holdout"
    variant: string
    variant_index: number
    variant_count: number
    completed_dates: number
    total_dates: number
  } | null
  run_id: string | null
  error: string | null
}

export type PeriodMetrics = {
  first_date: string
  last_date: string
  date_count: number
  draw_count: number
  brier: number
  mean_hits: number
  uniform_mean_hits: number
}

type Interval = { metric: string; difference: number; lower: number; upper: number }
export type RankedVariant = Variant & {
  input_size: number
  development: PeriodMetrics
  holdout: PeriodMetrics | null
  holdout_intervals: Interval[]
  interval_block_dates: number | null
}

export type SavedRun = {
  run_id: string
  selected: string
  metric: Metric
  first_draw: string
  last_draw: string
  synthetic: boolean
  study?: boolean
}

export type Gain = [difference: number, lower: number | null, upper: number | null]

export type Comparison = SavedRun & {
  ranked: RankedVariant[]
  fair_brier: number
  fair_hits: number
  config: { seed: number; windows?: [number, number] }
  replay_seconds: number
  study_details?: {
    block_dates: number
    matched_gains: Record<string, { control: string; gains: { mean_hits: Gain; brier: Gain } }>
  }
}

type Response<T> = { ok: true; value: T } | { ok: false; error: string }
export type Bridge = {
  get_setup(): Promise<Setup>
  choose_history(): Promise<Response<Dataset | null>>
  start_comparison(variants: Variant[], metric: Metric): Promise<Response<Job>>
  start_freshness_study(): Promise<Response<Job>>
  get_status(): Promise<Job>
  cancel_comparison(): Promise<Job>
  list_comparisons(): Promise<Response<SavedRun[]>>
  open_comparison(runId: string): Promise<Response<Comparison>>
  use_comparison_history(runId: string): Promise<Response<Dataset>>
}

declare global {
  interface Window {
    pywebview?: { api: Bridge }
  }
}

export function unwrap<T>(response: Response<T>): T {
  if (!response.ok) throw new Error(response.error)
  return response.value
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}
