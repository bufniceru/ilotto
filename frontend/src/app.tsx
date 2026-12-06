import { useEffect, useRef, useState } from "react"
import { createRoot } from "react-dom/client"
import { CircleAlert, Layers3, Square } from "lucide-react"
import { type Bridge, type Comparison, type Dataset, type Job, type Metric, type SavedRun, type Setup,
  errorMessage, unwrap } from "./bridge"
import { ResultsView, SavedView } from "./results"
import { SetupView, type Draft, type Selection } from "./setup"
import { Button } from "./ui"

type Screen = "setup" | "results" | "saved"
const initialJob: Job = { state: "idle", progress: null, run_id: null, error: null }

function isActive(job: Job) {
  return job.state === "running" || job.state === "cancelling" || job.state === "saving"
}

function JobStatus({ job, onCancel }: { job: Job; onCancel(): void }) {
  if (job.state === "cancelled") return <p className="status notice" role="status">Replay cancelled.</p>
  if (!isActive(job)) return null
  const progress = job.progress
  return (
    <section className="status running-status" aria-label="Comparison progress">
      <div role="status">
        <strong>{job.state === "saving" ? "Saving comparison…" : job.state === "cancelling" ? "Cancelling after the current fit…" : progress?.phase ?? "Preparing replay…"}</strong>
        {progress && <span>{progress.variant} · Variant {progress.variant_index} of {progress.variant_count} · {progress.completed_dates} of {progress.total_dates} dates</span>}
      </div>
      <progress aria-label="Dates completed for current variant" max={progress?.total_dates ?? 1} value={progress?.completed_dates} />
      <Button variant="outline" disabled={job.state !== "running"} onClick={onCancel}><Square /> Cancel</Button>
    </section>
  )
}

function App() {
  const [bridge, setBridge] = useState<Bridge | null>(null)
  const [setup, setSetup] = useState<Setup | null>(null)
  const [history, setHistory] = useState<Dataset | null>(null)
  const [variants, setVariants] = useState<Draft[]>([{ key: 0, name: "Group 1", feature_ids: [] }])
  const [active, setActive] = useState<Selection>(0)
  const nextId = useRef(1)
  const [metric, setMetric] = useState<Metric>("brier")
  const [screen, setScreen] = useState<Screen>("setup")
  const [job, setJob] = useState(initialJob)
  const [result, setResult] = useState<Comparison | null>(null)
  const [runs, setRuns] = useState<SavedRun[]>([])
  const [pending, setPending] = useState(false)
  const [error, setError] = useState("")
  const running = isActive(job)

  useEffect(() => {
    let disposed = false
    let connected = false
    const timer = window.setTimeout(() => setError("Open this interface with the iLotto desktop command."), 10000)

    async function connect() {
      const api = window.pywebview?.api
      if (typeof api?.get_setup !== "function" || connected) return
      connected = true
      window.clearTimeout(timer)
      try {
        const catalog = await api.get_setup()
        if (disposed) return
        setSetup(catalog)
        setBridge(api)
        setError("")
      } catch (reason) {
        if (!disposed) setError(errorMessage(reason))
      }
    }

    window.addEventListener("pywebviewready", connect)
    void connect()
    return () => {
      disposed = true
      window.clearTimeout(timer)
      window.removeEventListener("pywebviewready", connect)
    }
  }, [])

  useEffect(() => {
    if (!bridge || !running) return
    const api = bridge
    let disposed = false
    let timer: number | undefined

    async function poll() {
      try {
        const latest = await api.get_status()
        if (disposed) return
        if (latest.state === "complete" && latest.run_id) {
          try {
            const completed = unwrap(await api.open_comparison(latest.run_id))
            if (disposed) return
            setResult(completed)
            setScreen("results")
            setError("")
            window.scrollTo(0, 0)
          } catch (reason) {
            if (disposed) return
            setError(errorMessage(reason))
          }
        }
        setJob(latest)
        if (isActive(latest)) timer = window.setTimeout(poll, 350)
      } catch (reason) {
        if (disposed) return
        setError(errorMessage(reason))
        timer = window.setTimeout(poll, 1000)
      }
    }

    void poll()
    return () => { disposed = true; window.clearTimeout(timer) }
  }, [bridge, running])

  async function act(action: (api: Bridge) => Promise<void>) {
    if (!bridge) return
    setPending(true)
    setError("")
    try { await action(bridge) }
    catch (reason) { setError(errorMessage(reason)) }
    finally { setPending(false) }
  }

  function navigate(target: Screen) {
    setScreen(target)
    setError("")
    window.scrollTo(0, 0)
    if (target === "saved") void act(async (api) => setRuns(unwrap(await api.list_comparisons())))
  }

  function addVariant() {
    const names = new Set(variants.map((variant) => variant.name.trim().toLowerCase()))
    let number = variants.length + 1
    while (names.has(`group ${number}`)) number += 1
    const key = nextId.current++
    setVariants([...variants, { key, name: `Group ${number}`, feature_ids: [] }])
    setActive(key)
  }

  function removeVariant() {
    const remaining = variants.filter((variant) => variant.key !== active)
    setVariants(remaining)
    setActive(remaining[0]?.key ?? null)
  }

  function start() {
    void act(async (api) => setJob(unwrap(await api.start_comparison(
      variants.map(({ name, feature_ids }) => ({ name, feature_ids })), metric,
    ))))
  }

  function startStudy() {
    void act(async (api) => setJob(unwrap(await api.start_freshness_study())))
  }

  function reuse() {
    if (!result) return
    void act(async (api) => {
      const dataset = unwrap(await api.use_comparison_history(result.run_id))
      setHistory(dataset)
      if (!result.study) {
        const restored = result.ranked.map(({ name, feature_ids }) => ({ name, feature_ids, key: nextId.current++ }))
        setMetric(result.metric)
        setVariants(restored)
        setActive(restored[0]?.key ?? null)
      }
      setJob(initialJob)
      navigate("setup")
    })
  }

  const notification = error || job.error

  return (
    <>
      <header className="app-bar">
        <div className="bar-inner">
          <div className="brand"><span className="brand-icon"><Layers3 size={20} aria-hidden="true" /></span>
            <strong>iLotto</strong><span className="brand-detail">Lotto 6/49</span></div>
          <nav aria-label="Main">
            <button type="button" aria-current={screen === "setup" ? "page" : undefined} onClick={() => navigate("setup")}>Setup</button>
            <button type="button" aria-current={screen === "results" ? "page" : undefined} disabled={!result} onClick={() => navigate("results")}>Results</button>
            <button type="button" aria-current={screen === "saved" ? "page" : undefined} disabled={!setup || pending} onClick={() => navigate("saved")}>Saved comparisons</button>
          </nav>
        </div>
      </header>

      <main className="workspace">
        {notification && <p className="status error-status" role="alert"><CircleAlert size={18} /> {notification}</p>}
        <JobStatus job={job} onCancel={() => void act(async (api) => {
          const latest = await api.cancel_comparison()
          if (isActive(latest)) setJob(latest)
        })} />
        {!setup && !notification && <p className="status notice" role="status">Connecting to iLotto…</p>}
        {setup && screen === "setup" && (
          <SetupView setup={setup} history={history} variants={variants} active={active} metric={metric}
            busy={running} pending={pending} onSelect={setActive} onMetric={setMetric} onStart={start}
            onStartStudy={startStudy}
            onChooseHistory={() => void act(async (api) => {
              const selected = unwrap(await api.choose_history())
              if (selected) {
                setHistory(selected)
                setJob(initialJob)
              }
            })}
            onAdd={addVariant} onRemove={removeVariant}
            onRename={(name) => setVariants((current) => current.map((variant) => variant.key === active ? { ...variant, name } : variant))}
            onToggle={(id, checked) => setVariants((current) => current.map((variant) => variant.key === active ? {
              ...variant, feature_ids: checked ? [...variant.feature_ids, id] : variant.feature_ids.filter((feature) => feature !== id),
            } : variant))}
          />
        )}
        {screen === "results" && setup && result && <ResultsView comparison={result} features={setup.features}
          busy={running || pending} onReuse={reuse} />}
        {screen === "saved" && <SavedView runs={runs} pending={pending} onOpen={(id) => void act(async (api) => {
          setResult(unwrap(await api.open_comparison(id)))
          navigate("results")
        })} />}
      </main>
    </>
  )
}

createRoot(document.getElementById("root")!).render(<App />)
