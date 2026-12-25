import { ReactNode, useCallback, useEffect, useMemo, useState } from "react";



import {



  Bar,



  BarChart,



  CartesianGrid,



  Legend,



  Line,



  LineChart,



  ResponsiveContainer,



  Tooltip,



  XAxis,



  YAxis,



} from "recharts";



import {



  api,



  Building,



  Dataset,



  defaultMeasurement,



  Experiment,



  ForecastPoint,



  MeasurementConfig,



} from "./api";
import { aheadText, buildingName, ExplainabilityPage, FEATURE_NAMES, modelName, ScenarioPage, StudyTransfer } from "./ModelPages";
import { StudyPage } from "./StudyPage";







type Page =



  | "overview"
  | "study"



  | "dataset"



  | "occupancy"



  | "energy"



  | "transfer"



  | "robustness"



  | "models"



  | "explainability"



  | "scenario"



  | "reports";







const navigation: { id: Page; label: string; icon: string }[] = [



  { id: "overview", label: "Overview", icon: "⌂" },
  { id: "study", label: "Study results", icon: "✓" },



  { id: "dataset", label: "Dataset explorer", icon: "▦" },



  { id: "occupancy", label: "Occupancy forecasting", icon: "◌" },



  { id: "energy", label: "Energy forecasting", icon: "ϟ" },



  { id: "transfer", label: "Cross-building", icon: "⇄" },



  { id: "robustness", label: "Robustness", icon: "⊙" },



  { id: "models", label: "Model comparison", icon: "▥" },



  { id: "explainability", label: "Explainability", icon: "✦" },



  { id: "scenario", label: "Scenario simulator", icon: "◈" },



  { id: "reports", label: "Research reports", icon: "≡" },



];







function App() {



  const [page, setPage] = useState<Page>("overview");



  const [datasets, setDatasets] = useState<Dataset[]>([]);



  const [buildings, setBuildings] = useState<Building[]>([]);



  const [experiments, setExperiments] = useState<Experiment[]>([]);



  const [measurement, setMeasurement] = useState<MeasurementConfig>(defaultMeasurement);



  const [health, setHealth] = useState("checking");



  const [error, setError] = useState<string | null>(null);







  const refresh = useCallback(async () => {



    try {



      const [healthResponse, datasetResponse, buildingResponse, experimentResponse] =



        await Promise.all([api.health(), api.datasets(), api.buildings(), api.experiments()]);



      setHealth(healthResponse.status);



      setDatasets(datasetResponse);



      setBuildings(buildingResponse);



      setExperiments(experimentResponse);



      setError(null);



    } catch (reason) {



      setHealth("offline");



      setError(reason instanceof Error ? reason.message : "Backend unavailable");



    }



  }, []);







  useEffect(() => {



    void refresh();



  }, [refresh]);







  return (



    <div className="app-shell">



      <aside className="sidebar">



        <div className="brand-block">



          <div className="brand-mark">CE</div>



          <div>



            <div className="brand-name">Campus Energy</div>



            <div className="brand-subtitle">Research intelligence</div>



          </div>



        </div>



        <div className="workspace-label">WORKSPACE</div>



        <nav className="nav-list">



          {navigation.map((item) => (



            <button



              key={item.id}



              className={`nav-item ${page === item.id ? "active" : ""}`}



              onClick={() => setPage(item.id)}



            >



              <span className="nav-icon" aria-hidden="true">{item.icon}</span>



              <span>{item.label}</span>



            </button>



          ))}



        </nav>



        <div className="sidebar-footer">



          <div className={`status-dot ${health === "ok" ? "online" : ""}`} />



          <div>



            <strong>API {health}</strong>



            <span>Local research runtime</span>



          </div>



        </div>



      </aside>



      <main className="main-content">



        <header className="topbar">



          <div>



            <div className="eyebrow">RESEARCH PLATFORM / 2026</div>



            <h1>{navigation.find((item) => item.id === page)?.label}</h1>



          </div>



          <div className="topbar-actions">



            <span className="integrity-badge">



              <span className="status-dot online" /> Leakage-safe mode



            </span>



            <button className="icon-button" onClick={() => void refresh()} aria-label="Refresh data">



              ↻



            </button>



          </div>



        </header>



        {error && <div className="alert">Backend data is unavailable: {error}</div>}



        {page === "overview" && <Overview buildings={buildings} datasets={datasets} experiments={experiments} />}
        {page === "study" && <StudyPage />}



        {page === "dataset" && <DatasetExplorer datasets={datasets} measurement={measurement} onMeasurementChange={setMeasurement} onRefresh={refresh} />}



        {page === "occupancy" && <OccupancyPage buildings={buildings} experiments={experiments} onRefresh={refresh} />}



        {page === "energy" && <EnergyPage buildings={buildings} experiments={experiments} measurement={measurement} onMeasurementChange={setMeasurement} onRefresh={refresh} />}



        {page === "transfer" && <TransferPage buildings={buildings} experiments={experiments} measurement={measurement} onMeasurementChange={setMeasurement} onRefresh={refresh} />}



        {page === "robustness" && <RobustnessPage buildings={buildings} experiments={experiments} measurement={measurement} onMeasurementChange={setMeasurement} onRefresh={refresh} />}



        {page === "models" && <ModelPage experiments={experiments} />}



        {page === "explainability" && <ExplainabilityPage experiments={experiments} />}



        {page === "scenario" && <ScenarioPage experiments={experiments} />}



        {page === "reports" && <ReportsPage experiments={experiments} />}



      </main>



    </div>



  );



}







function StatCard({ label, value, detail, tone = "blue" }: { label: string; value: string; detail: string; tone?: string }) {



  return (



    <div className="stat-card">



      <div className={`stat-accent ${tone}`} />



      <span className="card-label">{label}</span>



      <strong className="stat-value">{value}</strong>



      <span className="stat-detail">{detail}</span>



    </div>



  );



}







function SectionHeader({ title, subtitle, action }: { title: string; subtitle?: string; action?: ReactNode }) {



  return (



    <div className="section-header">



      <div>



        <h2>{title}</h2>



        {subtitle && <p>{subtitle}</p>}



      </div>



      {action}



    </div>



  );



}







function EmptyState({ children }: { children: ReactNode }) {



  return <div className="empty-state">{children}</div>;



}







function MeasurementEditor({



  value,



  onChange,



}: {



  value: MeasurementConfig;



  onChange: (value: MeasurementConfig) => void;



}) {



  const update = <K extends keyof MeasurementConfig>(key: K, next: MeasurementConfig[K]) =>



    onChange({ ...value, [key]: next });



  return (



    <div className="measurement-editor">



      <div className="measurement-title">Explicit energy measurement semantics</div>



      <label>Source unit<select value={value.source_unit} onChange={(event) => update("source_unit", event.target.value as MeasurementConfig["source_unit"])}><option value="W">W</option><option value="kW">kW</option><option value="Wh">Wh</option><option value="kWh">kWh</option></select></label>



      <label>Semantics<select value={value.semantics} onChange={(event) => update("semantics", event.target.value as MeasurementConfig["semantics"])}><option value="instantaneous_power">Instantaneous power</option><option value="interval_energy">Interval energy</option><option value="cumulative_energy">Cumulative energy</option></select></label>



      <label>Target unit<select value={value.target_unit} onChange={(event) => update("target_unit", event.target.value as MeasurementConfig["target_unit"])}><option value="Wh">Wh</option><option value="kWh">kWh</option></select></label>



      <label>Source column<input value={value.source_column ?? ""} placeholder="Optional exact label" onChange={(event) => update("source_column", event.target.value || undefined)} /></label>



      <label>Raw source interval (minutes)<input type="number" min="0.001" step="0.001" value={value.expected_interval_minutes ?? ""} onChange={(event) => update("expected_interval_minutes", event.target.value ? Number(event.target.value) : undefined)} /></label>



      <label>Irregular intervals<select value={value.irregular_interval_policy} onChange={(event) => update("irregular_interval_policy", event.target.value as MeasurementConfig["irregular_interval_policy"])}><option value="use_actual_interval">Use actual duration</option><option value="reject_gaps">Reject large gaps</option><option value="clip_to_expected">Clip large gaps</option></select></label>



      <label>Minimum energy coverage<input type="number" min="0.01" max="1" step="0.01" value={value.minimum_coverage ?? 1} onChange={(event) => update("minimum_coverage", Number(event.target.value))} /></label><span>Forecast grid: 10 minutes</span><label>Final interval<select value={value.last_interval_policy} onChange={(event) => update("last_interval_policy", event.target.value as MeasurementConfig["last_interval_policy"])}><option value="drop">Drop</option><option value="expected_duration">Use expected duration</option></select></label>



    </div>



  );



}







function useForecastData(experimentId: string | undefined, revision?: string) {



  const [forecasts, setForecasts] = useState<ForecastPoint[]>([]);



  const [loading, setLoading] = useState(false);



  const [error, setError] = useState<string | null>(null);



  useEffect(() => {



    if (!experimentId) {



      setForecasts([]);



      return;



    }



    let active = true;



    setLoading(true);



    setError(null);



    setForecasts([]);



    void api



      .forecasts(experimentId)



      .then((points) => { if (active) setForecasts(points); })



      .catch((reason) => { if (active) setError(reason instanceof Error ? reason.message : "Forecast request failed"); })



      .finally(() => { if (active) setLoading(false); });



    return () => { active = false; };



  }, [experimentId, revision]);



  return { forecasts, loading, error };



}







function ForecastChart({ forecasts, title = "Persisted forecast" }: { forecasts: ForecastPoint[]; title?: string }) {



  const chartData = useMemo(() => {



    if (!forecasts.length) return [];



    const latestIssue = forecasts.reduce((latest, point) =>



      point.issue_timestamp > latest ? point.issue_timestamp : latest,



      forecasts[0].issue_timestamp,



    );



    return forecasts



      .filter((point) => point.issue_timestamp === latestIssue)



      .map((point) => ({



        horizon: aheadText(point.horizon_step),



        actual: point.actual ?? undefined,



        p10: point.p10 ?? undefined,



        p50: point.p50 ?? undefined,



        p90: point.p90 ?? undefined,



        calibrated_lower: point.calibrated_lower ?? undefined,



        calibrated_upper: point.calibrated_upper ?? undefined,



      }));



  }, [forecasts]);
  const has = (key: "p10" | "p90" | "calibrated_lower" | "calibrated_upper") => chartData.some((point) => point[key] !== undefined);



  return (



    <div className="panel chart-panel">



      <SectionHeader title={title} subtitle={forecasts.length ? "Latest issue time from persisted results" : "No persisted forecast selected"} />



      {chartData.length ? (



        <div className="chart-wrap">



          <ResponsiveContainer width="100%" height="100%">



            <LineChart data={chartData}>



              <CartesianGrid strokeDasharray="3 3" stroke="#253149" vertical={false} />



              <XAxis dataKey="horizon" stroke="#73819a" tickLine={false} axisLine={false} />



              <YAxis stroke="#73819a" tickLine={false} axisLine={false} />



              <Tooltip contentStyle={{ background: "#111b2d", border: "1px solid #2a3852" }} />



              <Legend />



              <Line type="monotone" dataKey="actual" stroke="#d3dcea" dot={chartData.length <= 12} name="Actual" />



              <Line type="monotone" dataKey="p50" stroke="#5da9ff" strokeWidth={3} dot={false} name={has("p10") ? "P50 (middle forecast)" : "Forecast"} />



              {has("p10") && <Line type="monotone" dataKey="p10" stroke="#ae94ff" strokeDasharray="4 4" dot={false} name="P10" />}



              {has("calibrated_lower") && <Line type="monotone" dataKey="calibrated_lower" stroke="#c59aff" dot={false} strokeDasharray="2 2" name="Calibrated lower" />}



              {has("calibrated_upper") && <Line type="monotone" dataKey="calibrated_upper" stroke="#c59aff" dot={false} strokeDasharray="2 2" name="Calibrated upper" />}



              {has("p90") && <Line type="monotone" dataKey="p90" stroke="#41d5bb" strokeDasharray="4 4" dot={false} name="P90" />}



            </LineChart>



          </ResponsiveContainer>



        </div>



      ) : (



        <EmptyState>Run a real experiment to populate this chart. No static values are shown.</EmptyState>



      )}



    </div>



  );



}







const isBusy = (status: string) => /^(Queueing|queued|Experiment running)/.test(status);

function pollJob(jobId: string, setStatus: (value: string) => void, onComplete: (job: any) => void) {



  let cancelled = false;



  const poll = async () => {



    try {



      const job = await api.job(jobId);



      if (cancelled) return;



      setStatus(job.status === "running" ? "Experiment running… Six-hour and 24-hour forecasts can take several minutes. Runs go one at a time." : job.status);



      if (job.status === "completed" || job.status === "failed") {



        onComplete(job);



        return;



      }



      window.setTimeout(() => void poll(), 800);



    } catch (reason) {



      if (!cancelled) setStatus(reason instanceof Error ? reason.message : "Job polling failed");



    }



  };



  void poll();



  return () => {



    cancelled = true;



  };



}







function Overview({ buildings, datasets, experiments }: { buildings: Building[]; datasets: Dataset[]; experiments: Experiment[] }) {



  const latest = experiments.find((experiment) => experiment.status === "completed" && !experiment.model_name.endsWith("_occupancy") && experiment.metadata?.model_architecture?.forecast_preview?.length) ?? experiments.find((experiment) => !experiment.model_name.endsWith("_occupancy")) ?? experiments[0];



  const { forecasts } = useForecastData(latest?.experiment_id);



  const metricRows = experiments.filter((experiment) => experiment.status === "completed" && latest && comparisonKey(experiment) === comparisonKey(latest)).slice(0, 6).map((experiment) => ({



    model: modelName(experiment.model_name),



    mae: experiment.metrics["horizon_1_mae"] ?? experiment.metrics["horizon_1_p50_mae"],



    r2: experiment.metrics["horizon_1_r2"] ?? experiment.metrics["horizon_1_p50_r2"],



  }));



  return (



    <div className="page-stack">



      <div className="hero-panel">



        <div>



          <span className="eyebrow">OCCUPANCY-AWARE FORECASTING</span>



          <h2>Make every forecast explainable.</h2>



          <p>One research workspace for data quality, multi-horizon energy prediction, uncertainty and cross-building transfer.</p>



        </div>



        <div className="hero-metric"><span>ACTIVE HORIZON</span><strong>{latest ? `${latest.metadata?.forecast_horizon_steps ?? "—"}` : "—"}</strong><small>Persisted result steps</small></div>



      </div>



      <div className="stats-grid">



        <StatCard label="Buildings analysed" value={String(buildings.length || "—")} detail="From registered audit coverage" />



        <StatCard label="Experiments" value={String(experiments.length || "—")} detail="Persisted actual runs" tone="teal" />



        <StatCard label="Datasets" value={String(datasets.length || "—")} detail="Audited local sources" tone="purple" />



        <StatCard label="Research status" value={experiments.length ? "Active" : "Ready"} detail="No fabricated results" tone="orange" />



      </div>



      <div className="two-column-grid">



        <ForecastChart forecasts={forecasts} title={latest ? `Latest saved forecast · ${buildingName(latest.building_id)} · Wh` : "Latest saved forecast"} />



        <div className="panel"><SectionHeader title="Compatible model performance" subtitle="Matching evaluation samples and feature settings" /><div className="table-wrap"><table><thead><tr><th>Model</th><th>MAE</th><th>R²</th></tr></thead><tbody>{metricRows.length ? metricRows.map((row, index) => <tr key={`${row.model}-${index}`}><td>{row.model}</td><td>{row.mae == null ? "—" : row.mae.toFixed(3)}</td><td>{row.r2 == null ? "—" : row.r2.toFixed(3)}</td></tr>) : <tr><td colSpan={3} className="empty-cell">No completed experiments yet.</td></tr>}</tbody></table></div></div>



      </div>



    </div>



  );



}







function DatasetExplorer({ datasets, measurement, onMeasurementChange, onRefresh }: { datasets: Dataset[]; measurement: MeasurementConfig; onMeasurementChange: (value: MeasurementConfig) => void; onRefresh: () => Promise<void> }) {



  const [rootPath, setRootPath] = useState("data/raw/i_blend");



  const [audit, setAudit] = useState<Record<string, any> | null>(null);



  const [status, setStatus] = useState("");



  const [loading, setLoading] = useState(false);



  const dataset = datasets[0];



  const coverage = (dataset?.audit?.coverage_by_kind ?? {}) as Record<string, { start?: string; end?: string; rows?: number }>;



  const runAudit = async () => {



    setLoading(true); setStatus("Auditing source files…");



    try { const result = await api.audit(rootPath, measurement); setAudit(result); setStatus(result.research_ready ? "Audit complete: research-ready unit semantics supplied." : "Audit complete: energy semantics still need resolution."); await onRefresh(); } catch (reason) { setStatus(reason instanceof Error ? reason.message : "Audit failed"); } finally { setLoading(false); }



  };



  return <div className="page-stack"><SectionHeader title="Dataset explorer" subtitle="Audit source coverage and physical units before training." /><div className="control-panel"><label>Dataset root<input value={rootPath} onChange={(event) => setRootPath(event.target.value)} /></label><button className="primary-button" disabled={loading} onClick={() => void runAudit()}>{loading ? "Auditing…" : "Audit dataset"}</button></div><MeasurementEditor value={measurement} onChange={onMeasurementChange} /><div className="notice-line">{status}</div><div className="stats-grid small"><StatCard label="Energy rows" value={coverage.energy?.rows?.toLocaleString() ?? "—"} detail={coverage.energy?.start ? `${coverage.energy.start.slice(0, 10)} → ${coverage.energy.end?.slice(0, 10)}` : "Audit required"} /><StatCard label="Occupancy rows" value={coverage.occupancy?.rows?.toLocaleString() ?? "—"} detail="Ten-minute source coverage" tone="teal" /><StatCard label="Weather rows" value={coverage.weather?.rows?.toLocaleString() ?? "—"} detail="Observed overlap only" tone="orange" /></div><div className="two-column-grid"><div className="panel"><SectionHeader title="Source coverage" /><div className="coverage-list">{Object.entries(coverage).map(([kind, value]) => <div className="coverage-row" key={kind}><span className="coverage-kind">{kind}</span><span>{value.rows?.toLocaleString() ?? "—"} rows</span><span>{value.start?.slice(0, 10) ?? "—"} → {value.end?.slice(0, 10) ?? "—"}</span></div>)}{!Object.keys(coverage).length && <EmptyState>Audit a licensed I-BLEND directory to populate this view.</EmptyState>}</div></div><div className="panel"><SectionHeader title="Unit readiness" /><p className="chart-note">The selected source unit and measurement semantics are sent with every energy operation. No unit is inferred from magnitude.</p><div className="policy-card"><strong>{audit?.research_ready ?? dataset?.audit?.research_ready ? "Research-ready" : "Awaiting explicit unit audit"}</strong><span>Never inferred from magnitude</span></div></div></div></div>;



}







function OccupancyPage({ buildings, experiments, onRefresh }: { buildings: Building[]; experiments: Experiment[]; onRefresh: () => Promise<void> }) {



  const [building, setBuilding] = useState(buildings[0]?.building_id ?? "");



  const [model, setModel] = useState("seasonal_naive");



  const [status, setStatus] = useState("Select a building and run an occupancy experiment.");



  const occupancyExperiments = experiments.filter((item) => item.model_name.endsWith("_occupancy"));



  const selected = occupancyExperiments[0];



  useEffect(() => { if (!building && buildings[0]) setBuilding(buildings[0].building_id); }, [building, buildings]);



  const preview = (selected?.metadata?.model_architecture?.forecast_preview ?? []) as any[];



  // One forecast per moment: the 10-minute-ahead value, drawn against the time it is for.
  const chartData = preview.flatMap((row) => (row.horizons ?? []).filter((point: any) => point.horizon_step === 1)).map((point) => ({ time: new Date(point.timestamp).toLocaleString("en-IN", { timeZone: "Asia/Kolkata", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }), actual: point.actual, predicted: point.predicted }));



  const run = async () => {



    if (!building) { setStatus("Register a dataset and building first."); return; }



    setStatus("Queueing occupancy experiment…");



    try { const job = await api.occupancyTrain({ building_id: building, lookback_hours: 3, horizon: "1h", model_name: model, occupancy_model_name: model }); pollJob(job.job_id, setStatus, async (done) => { setStatus(done.status === "completed" ? "Occupancy experiment completed." : done.error ?? "Occupancy experiment failed"); if (done.status === "completed") await onRefresh(); }); } catch (reason) { setStatus(reason instanceof Error ? reason.message : "Occupancy request failed"); }



  };



  return <div className="page-stack"><SectionHeader title="Occupancy forecasting" subtitle="Forecast occupancy first; use only out-of-sample issue-time predictions in energy experiments." action={<span className="soft-badge teal">Issue-time bounded</span>} /><div className="control-panel"><label>Building<select value={building} onChange={(event) => setBuilding(event.target.value)}><option value="">Select building</option>{buildings.map((item) => <option key={item.building_id} value={item.building_id}>{buildingName(item.building_id)}</option>)}</select></label><label>Model<select value={model} onChange={(event) => setModel(event.target.value)}><option value="seasonal_naive">Seasonal naive</option><option value="tree">HistGradientBoosting</option></select></label><button className="primary-button" disabled={isBusy(status)} onClick={() => void run()}>Run occupancy experiment →</button></div><div className="notice-line">{status}</div><div className="two-column-grid"><div className="panel chart-panel"><SectionHeader title="Observed vs predicted occupancy" subtitle={selected ? `${buildingName(selected.building_id)} · ${modelName(selected.model_name)} · 10 minutes ahead` : "No occupancy experiment selected"} />{chartData.length ? <div className="chart-wrap"><ResponsiveContainer width="100%" height="100%"><LineChart data={chartData}><CartesianGrid strokeDasharray="3 3" stroke="#253149" vertical={false} /><XAxis dataKey="time" minTickGap={40} stroke="#73819a" /><YAxis stroke="#73819a" /><Tooltip contentStyle={{ background: "#111b2d", border: "1px solid #2a3852" }} /><Legend /><Line dataKey="actual" stroke="#d3dcea" name="Actual" /><Line dataKey="predicted" stroke="#41d5bb" name="Predicted" /></LineChart></ResponsiveContainer></div> : <EmptyState>No persisted occupancy results yet.</EmptyState>}</div><div className="panel"><SectionHeader title="Model policy" /><div className="policy-card"><strong>Operational forecast</strong><span>Predicted values only</span><p>Actual future occupancy is never supplied to the operational energy configuration. Oracle occupancy remains a separate diagnostic.</p></div><div className="mini-list"><span>Buildings in scope</span><strong>{buildings.length || "—"}</strong></div></div></div></div>;



}







function MetricsTable({ run }: { run: Experiment }) {
  const names = Array.from(new Set(Object.keys(run.metrics).filter((key) => key.startsWith("horizon_")).map((key) => key.replace(/^horizon_\d+_/, ""))));
  const steps = Array.from({ length: run.metadata?.forecast_horizon_steps ?? 1 }, (_, index) => index + 1).filter((step, _, all) => all.length <= 12 || step % 6 === 0);
  return <div className="table-wrap"><table><thead><tr><th>Ahead</th>{names.map((name) => <th key={name}>{name.replaceAll("_", " ")}</th>)}</tr></thead><tbody>{steps.map((step) => <tr key={step}><td>{aheadText(step)}</td>{names.map((name) => { const value = run.metrics[`horizon_${step}_${name}`]; return <td key={name}>{value == null ? "—" : Number(value).toFixed(2)}</td>; })}</tr>)}</tbody></table></div>;
}

function EnergyPage({ buildings, experiments, measurement, onMeasurementChange, onRefresh }: { buildings: Building[]; experiments: Experiment[]; measurement: MeasurementConfig; onMeasurementChange: (value: MeasurementConfig) => void; onRefresh: () => Promise<void> }) {



  const [building, setBuilding] = useState(buildings[0]?.building_id ?? "");



  const [horizon, setHorizon] = useState("1h");



  const [model, setModel] = useState("lightgbm");



  const [status, setStatus] = useState("Select a building and generate a forecast.");



  const [features, setFeatures] = useState("E_predicted_occupancy");



  const [resultId, setResultId] = useState("");



  const energyExperiments = experiments.filter((item) => item.status === "completed" && !item.model_name.endsWith("_occupancy") && !item.model_name.startsWith("transfer_") && !item.model_name.startsWith("robustness_"));



  const selected = energyExperiments.find((item) => item.experiment_id === resultId) ?? energyExperiments.find((item) => item.building_id === building && item.metadata?.hyperparameters?.horizon === horizon && item.feature_configuration === features);



  useEffect(() => { if (!building && buildings[0]) setBuilding(buildings[0].building_id); }, [building, buildings]);



  const { forecasts, loading, error: forecastError } = useForecastData(selected?.experiment_id, selected?.metadata?.created_at);



  const generate = async () => {



    if (!building) { setStatus("Register a dataset and building first."); return; }



    setStatus("Queueing energy experiment…");



    try { const body = { building_id: building, horizon, lookback_hours: 3, model_name: model, feature_configuration: features, occupancy_mode: features === "F_oracle_occupancy_diagnostic" ? "oracle" : "predicted", diagnostic: features === "F_oracle_occupancy_diagnostic", occupancy_model_name: "seasonal_naive", energy_measurement: measurement };



      const job = model === "quantile_direct" ? await api.probabilistic(body) : await api.energyPredict(body); pollJob(job.job_id, setStatus, async (done) => { setStatus(done.status === "completed" ? "Forecast completed and persisted." : done.error ?? "Forecast failed"); if (done.status === "completed") { setResultId(done.result?.experiment_id ?? ""); await onRefresh(); } }); } catch (reason) { setStatus(reason instanceof Error ? reason.message : "Forecast request failed"); }



  };



  return <div className="page-stack"><SectionHeader title="Energy forecasting" subtitle="New runs train and score on August–September 2016 data, never on the final test period." /><div className="control-panel"><label>Building<select value={building} onChange={(event) => setBuilding(event.target.value)}><option value="">Select building</option>{buildings.map((item) => <option key={item.building_id} value={item.building_id}>{buildingName(item.building_id)}</option>)}</select></label><label>Horizon<select value={horizon} onChange={(event) => setHorizon(event.target.value)}><option value="10m">10 minutes</option><option value="1h">1 hour</option><option value="6h">6 hours</option><option value="24h">24 hours</option></select></label><label>Model<select value={model} onChange={(event) => setModel(event.target.value)}><option value="lightgbm">LightGBM</option><option value="linear_regression">Linear Regression</option><option value="decode_lstm">DECODE-style LSTM</option><option value="quantile_direct">Quantile + conformal</option></select></label><label>Energy features<select value={features} onChange={(event) => { setFeatures(event.target.value); setResultId(""); }}><option value="A_energy_only">Energy only</option><option value="B_energy_calendar">Energy + calendar</option><option value="C_energy_weather_calendar">Energy + weather + calendar</option><option value="D_historical_occupancy">Historical occupancy + weather + calendar</option><option value="E_predicted_occupancy">Predicted occupancy + weather + calendar</option><option value="F_oracle_occupancy_diagnostic">Oracle future occupancy (diagnostic)</option></select></label><button className="primary-button" disabled={isBusy(status)} onClick={() => void generate()}>Generate forecast →</button></div><MeasurementEditor value={measurement} onChange={onMeasurementChange} /><div className="notice-line">{status}</div>{loading && <div className="notice-line">Loading persisted forecast points…</div>}{forecastError && <div className="alert">{forecastError}</div>}<div className="two-column-grid"><ForecastChart forecasts={forecasts} title={selected ? `${buildingName(selected.building_id)} · ${modelName(selected.model_name)} · ${selected.metadata?.target_unit ?? ""}` : "Forecast trajectory"} /><div className="panel"><SectionHeader title="Forecast metadata" /><div className="interval-display"><span>Target unit</span><strong>{selected?.metadata?.target_unit ?? "—"}</strong><div><span>Measurement source</span><span>{selected?.metadata?.measurement_metadata?.energy_measurement_config?.source_unit ?? "—"}</span></div><div><span>Occupancy model</span><span>{selected?.metadata?.measurement_metadata?.occupancy_model ?? "—"}</span></div></div><div className="chart-note">No values are shown until a real backend experiment returns them.</div></div></div><div className="panel"><SectionHeader title="Per-horizon evaluation" subtitle="Raw quantile pinball losses and empirical calibrated interval metrics; coverage is not a guarantee." />{selected ? <MetricsTable run={selected} /> : <EmptyState>No completed result selected.</EmptyState>}</div></div>;



}







function TransferPage({ buildings, experiments, measurement, onMeasurementChange, onRefresh }: { buildings: Building[]; experiments: Experiment[]; measurement: MeasurementConfig; onMeasurementChange: (value: MeasurementConfig) => void; onRefresh: () => Promise<void> }) {



  const [target, setTarget] = useState(buildings[0]?.building_id ?? "");



  const [status, setStatus] = useState("Launch a leave-one-building-out experiment.");



  const [allFolds, setAllFolds] = useState(false);



  const transferRuns = experiments.filter((item) => item.status === "completed" && item.model_name.startsWith("transfer_"));

  const suiteKey = (item: Experiment) => item.metadata?.model_architecture?.transfer_suite_id ?? item.experiment_id;

  const suiteIds = Array.from(new Set(transferRuns.map(suiteKey)));

  const [suite, setSuite] = useState("");

  const selectedSuite = suite || suiteIds[0] || "";

  const suiteRuns = transferRuns.filter((item) => suiteKey(item) === selectedSuite);

  const completedFolds = new Set(suiteRuns.map((item) => item.building_id)).size;

  const transfer = suiteRuns[0];



  useEffect(() => { if (!target && buildings[0]) setTarget(buildings[0].building_id); }, [target, buildings]);



  const run = async () => { if (!target) { setStatus("Select a target building."); return; } setStatus("Queueing transfer experiment…"); try { const job = await api.transfer({ target_building: target, all_folds: allFolds, model_name: "lightgbm", horizon: "1h", lookback_hours: 3, feature_configuration: "B_energy_calendar", random_seed: 42, adaptation_days: [1, 3, 7, 14, 30], energy_measurement: measurement }); pollJob(job.job_id, setStatus, async (done) => { setStatus(done.status === "completed" ? "Transfer experiment completed." : done.error ?? "Transfer experiment failed"); if (done.status === "completed") await onRefresh(); }); } catch (reason) { setStatus(reason instanceof Error ? reason.message : "Transfer request failed"); } };



  return <div className="page-stack"><StudyTransfer /><SectionHeader title="Run a new experiment" subtitle="Runs use August–September 2016 data, never the final test period. Zero-shot uses no labelled target examples for fitting; historical target context is permitted at inference." /><div className="control-panel"><label>Saved suite<select value={selectedSuite} onChange={(event) => setSuite(event.target.value)}><option value="">Select suite</option>{suiteIds.map((id) => { const runs = transferRuns.filter((item) => suiteKey(item) === id); return <option key={id} value={id}>{modelName(runs[0].model_name).replace("Cross-building: ", "")} · {runs.length} building{runs.length === 1 ? "" : "s"} · {id.slice(0, 6)}</option>; })}</select></label><label>Unseen target<select value={target} onChange={(event) => setTarget(event.target.value)}><option value="">Select target</option>{buildings.map((item) => <option key={item.building_id} value={item.building_id}>{buildingName(item.building_id)}</option>)}</select></label><label>Workflow<select value={String(allFolds)} onChange={(event) => setAllFolds(event.target.value === "true")}><option value="false">Selected fold</option><option value="true">All seven folds</option></select></label><button className="primary-button" disabled={isBusy(status)} onClick={() => void run()}>Run transfer experiment →</button></div><MeasurementEditor value={measurement} onChange={onMeasurementChange} /><div className="notice-line">{status}</div><div className="stats-grid small"><StatCard label="Completed target folds" value={String(completedFolds)} detail="7 planned; completed results only" /><StatCard label="Adaptation budgets" value="5" detail="1 / 3 / 7 / 14 / 30 days" tone="teal" /><StatCard label="Saved transfer runs" value={String(suiteRuns.length)} detail="Completed runs in selected suite" tone="purple" /></div><div className="panel"><SectionHeader title="Transferability result" subtitle="Average error (MAE, Wh) over all forecast steps. Lower is better." />{transfer ? <TransferRows runs={suiteRuns} /> : <EmptyState>Awaiting a real transfer experiment.</EmptyState>}</div></div>;



}







function TransferRows({ runs }: { runs: Experiment[] }) {
  const days = [0, 1, 3, 7, 14, 30];
  const mean = (run: Experiment, day: number) => {
    const rows = ((run.metadata?.model_architecture?.transfer_rows ?? []) as any[]).filter((row) => row.days === day);
    return rows.length ? (rows.reduce((sum, row) => sum + row.mae, 0) / rows.length).toFixed(0) : "—";
  };
  return <div className="table-wrap"><table><thead><tr><th>New building</th>{days.map((day) => <th key={day}>{day === 0 ? "No data" : `${day} day${day === 1 ? "" : "s"}`}</th>)}</tr></thead><tbody>{runs.map((run) => <tr key={run.experiment_id}><td>{buildingName(run.building_id)}</td>{days.map((day) => <td key={day}>{mean(run, day)}</td>)}</tr>)}</tbody></table></div>;
}

function RobustnessTable({ run }: { run: Experiment }) {
  const c = run.metadata?.corruption_configuration ?? {};
  const steps = Array.from({ length: run.metadata?.forecast_horizon_steps ?? 1 }, (_, index) => index + 1);
  const value = (name: string, digits: number) => run.metrics[name] == null ? "—" : Number(run.metrics[name]).toFixed(digits);
  return <><p className="chart-note">{buildingName(run.building_id)} · occupancy missing {c.occupancy_missing_percent ?? 0}% · weather missing {c.weather_missing_percent ?? 0}% · occupancy noise {c.occupancy_noise_std ?? 0} · outage {c.outage_hours ?? 0} h · affected {Number(c.realized_exposure?.affected_test_issue_percent ?? 0).toFixed(0)}% of forecasts</p><div className="table-wrap"><table><thead><tr><th>Ahead</th><th>Error, clean data (Wh)</th><th>Error, faulty data (Wh)</th><th>Change</th></tr></thead><tbody>{steps.map((step) => <tr key={step}><td>{aheadText(step)}</td><td>{value(`clean_horizon_${step}_mae`, 1)}</td><td>{value(`corrupted_horizon_${step}_mae`, 1)}</td><td>{value(`horizon_${step}_mae_degradation_percent`, 2)}%</td></tr>)}</tbody></table></div></>;
}

function RobustnessPage({ buildings, experiments, measurement, onMeasurementChange, onRefresh }: { buildings: Building[]; experiments: Experiment[]; measurement: MeasurementConfig; onMeasurementChange: (value: MeasurementConfig) => void; onRefresh: () => Promise<void> }) {



  const [building, setBuilding] = useState(buildings[0]?.building_id ?? "");
  useEffect(() => { if (!building && buildings[0]) setBuilding(buildings[0].building_id); }, [building, buildings]);
  const [mode, setMode] = useState("combined");



  const [noise, setNoise] = useState(0);



  const [seed, setSeed] = useState(42);



  const [occupancyMissing, setOccupancyMissing] = useState(10);



  const [weatherMissing, setWeatherMissing] = useState(10);



  const [outage, setOutage] = useState(0);



  const [status, setStatus] = useState("Configure a controlled corruption experiment.");



  const robustness = experiments.find((item) => item.model_name.startsWith("robustness_"));



  const run = async () => { setStatus("Queueing robustness experiment…"); try { const job = await api.robustness({ building_id: building, model_name: "lightgbm", horizon: "1h", lookback_hours: 3, feature_configuration: mode === "weather" ? "C_energy_weather_calendar" : "E_predicted_occupancy", corruption_mode: mode, random_seed: seed, occupancy_noise_std: mode === "weather" ? 0 : noise, occupancy_missing_percent: mode === "weather" ? 0 : occupancyMissing, weather_missing_percent: mode === "occupancy" ? 0 : weatherMissing, outage_hours: outage, imputation_strategy: "causal", energy_measurement: measurement }); pollJob(job.job_id, setStatus, async (done) => { setStatus(done.status === "completed" ? "Robustness experiment completed." : done.error ?? "Robustness experiment failed"); if (done.status === "completed") await onRefresh(); }); } catch (reason) { setStatus(reason instanceof Error ? reason.message : "Robustness request failed"); } };



  return <div className="page-stack"><SectionHeader title="Robustness analysis" subtitle="Controlled sensor failures, corruption seeds and causal imputation." /><div className="control-panel"><label>Building<select value={building} onChange={(event) => setBuilding(event.target.value)}>{buildings.map((item) => <option key={item.building_id} value={item.building_id}>{buildingName(item.building_id)}</option>)}</select></label><label>Corruption experiment<select value={mode} onChange={(event) => setMode(event.target.value)}><option value="weather">Weather</option><option value="occupancy">Occupancy</option><option value="combined">Occupancy and weather</option></select></label><label>Random seed<input type="number" min="0" value={seed} onChange={(event) => setSeed(Number(event.target.value))} /></label><label>Occupancy noise (standard deviation)<input type="number" min="0" value={noise} onChange={(event) => setNoise(Number(event.target.value))} /></label><label>Occupancy missingness<select value={occupancyMissing} onChange={(event) => setOccupancyMissing(Number(event.target.value))}><option value={5}>5%</option><option value={10}>10%</option><option value={20}>20%</option><option value={30}>30%</option></select></label><label>Weather missingness<select value={weatherMissing} onChange={(event) => setWeatherMissing(Number(event.target.value))}><option value={5}>5%</option><option value={10}>10%</option><option value={20}>20%</option><option value={30}>30%</option></select></label><label>Outage duration<select value={outage} onChange={(event) => setOutage(Number(event.target.value))}><option value={0}>Random missingness</option><option value={6}>6 hours</option><option value={24}>24 hours</option></select></label><button className="secondary-button" disabled={isBusy(status)} onClick={() => void run()}>Run robustness experiment</button></div><MeasurementEditor value={measurement} onChange={onMeasurementChange} /><div className="notice-line">{status}</div><div className="panel"><SectionHeader title="Performance degradation" subtitle="Latest run. The same forecasts with clean and with faulty sensor data." />{robustness ? <RobustnessTable run={robustness} /> : <EmptyState>No robustness experiment result yet.</EmptyState>}</div></div>;



}







function comparisonKey(item: Experiment) {

  const m = item.metadata ?? {};

  return JSON.stringify([item.dataset_id, m.dataset_version, item.building_id, m.target_unit, m.forecast_horizon_steps, m.test_period, item.feature_configuration, m.measurement_metadata?.energy_measurement_config, m.model_architecture?.evaluation_sample_hash]);

}



function ModelPage({ experiments }: { experiments: Experiment[] }) {

  const eligible = experiments.filter((item) => item.status === "completed" && typeof (item.metrics.horizon_1_mae ?? item.metrics.horizon_1_p50_mae) === "number" && item.metadata?.test_period && !item.model_name.endsWith("_occupancy"));

  const [referenceId, setReferenceId] = useState("");

  const groupSize = (item: Experiment) => new Set(eligible.filter((other) => comparisonKey(other) === comparisonKey(item)).map((other) => other.model_name)).size;
  const reference = eligible.find((item) => item.experiment_id === referenceId) ?? eligible.find((item) => groupSize(item) > 1) ?? eligible[0];

  const compatible = reference ? eligible.filter((item) => comparisonKey(item) === comparisonKey(reference)) : [];

  const data = compatible.map((item) => ({ name: modelName(item.model_name), mae: item.metrics.horizon_1_mae ?? item.metrics.horizon_1_p50_mae }));

  return <div className="page-stack"><SectionHeader title="Model comparison" subtitle="Only matching dataset, building, units, horizon, test sample, features and measurement settings are compared." /><label>Reference experiment<select value={reference?.experiment_id ?? ""} onChange={(event) => setReferenceId(event.target.value)}><option value="">Select reference</option>{eligible.map((item) => <option key={item.experiment_id} value={item.experiment_id}>{buildingName(item.building_id)} · {aheadText(item.metadata?.forecast_horizon_steps ?? 1)} · {FEATURE_NAMES[item.feature_configuration?.charAt(0)] ?? "other inputs"} · {modelName(item.model_name)} · {String(item.metadata?.test_period?.start).slice(0, 7)}</option>)}</select></label><div className="panel chart-panel">{data.length ? <div className="chart-wrap large"><ResponsiveContainer width="100%" height="100%"><BarChart data={data}><CartesianGrid strokeDasharray="3 3" stroke="#253149" vertical={false} /><XAxis dataKey="name" stroke="#73819a" /><YAxis stroke="#73819a" /><Tooltip /><Bar dataKey="mae" fill="#5da9ff" name="MAE" /></BarChart></ResponsiveContainer></div> : <EmptyState>No compatible completed experiments.</EmptyState>}</div><div className="notice-line">{compatible.length === 1 ? "1 matching run" : `${compatible.length} matching runs`}. Bars show the average error 10 minutes ahead; lower is better. Runs with other settings are left out.</div></div>;

}



function ReportsPage({ experiments }: { experiments: Experiment[] }) { const [status, setStatus] = useState(""); const generate = async (id: string) => { try { const result = await api.report(id, "Campus Energy Forecasting Research Report"); setStatus(`Report generated: ${result.path}`); window.open(`/api/reports/${id}.html`, "_blank", "noopener,noreferrer"); } catch (reason) { setStatus(reason instanceof Error ? reason.message : "Report generation failed"); } }; return <div className="page-stack"><SectionHeader title="Research reports" subtitle="HTML reports contain configuration, actual metrics, limitations and reproducibility metadata." /><div className="notice-line">{status}</div><div className="panel"><div className="table-wrap"><table><thead><tr><th>Experiment</th><th>Building</th><th>Model</th><th>Ahead</th><th>Status</th><th>Report</th></tr></thead><tbody>{experiments.length ? experiments.map((experiment) => <tr key={experiment.experiment_id}><td className="mono">{experiment.experiment_id.slice(0, 12)}</td><td>{buildingName(experiment.building_id)}</td><td>{modelName(experiment.model_name)}</td><td>{aheadText(experiment.metadata?.forecast_horizon_steps ?? 1)}</td><td><span className="soft-badge teal">{experiment.status}</span></td><td><button className="link-button" onClick={() => void generate(experiment.experiment_id)}>Generate HTML</button></td></tr>) : <tr><td colSpan={6} className="empty-cell">No actual experiment records available.</td></tr>}</tbody></table></div></div></div>; }







export default App;

