import { useEffect, useState } from "react";
import { api, type Experiment, type ScenarioResult, type TransferScore } from "./api";

const BUILDING_NAMES: Record<string, string> = {
  acb: "Academic", bh: "Boys hostel", db: "Dining", gh: "Girls hostel", lb: "Library", lcb: "Lecture", srb: "Facilities",
};
const HORIZONS = ["10m", "1h", "6h", "24h"];
const DAYS = [0, 1, 3, 7, 14, 30];
const TOP = 10;

export const buildingName = (id?: string | null) => BUILDING_NAMES[id ?? ""] ?? id ?? "Unknown";
const message = (reason: unknown, fallback: string) => (reason instanceof Error ? reason.message : fallback);
const signed = (value: number, digits = 1) => `${value > 0 ? "+" : ""}${value.toFixed(digits)}`;

export const FEATURE_NAMES: Record<string, string> = {
  A: "energy only", B: "energy and calendar", C: "energy, weather and calendar", D: "past occupancy", E: "predicted occupancy", F: "actual future occupancy (diagnostic)",
};
const MODEL_NAMES: Record<string, string> = {
  lightgbm: "LightGBM", lightgbm_change: "LightGBM (predicts change)", random_forest: "Random Forest", linear_regression: "Linear Regression", decode_lstm: "DECODE-style LSTM", quantile_direct_conformal: "Quantile + conformal", seasonal_naive_occupancy: "Seasonal naive occupancy", tree_occupancy: "Gradient boosting occupancy",
};
export function modelName(name: string): string {
  const [, prefix, rest] = name.match(/^(transfer|robustness)_(.*)$/) ?? [];
  return prefix ? `${prefix === "transfer" ? "Cross-building" : "Robustness"}: ${modelName(rest)}` : MODEL_NAMES[name] ?? name.replaceAll("_", " ");
}
export const aheadText = (steps: number) => (steps < 6 ? `${steps * 10} min` : `${steps / 6} h`);

function modelLabel(item: Experiment) {
  const steps = item.metadata?.forecast_horizon_steps ?? 1;
  const ahead = steps === 1 ? "10 minutes" : `${(steps * 10) / 60} hour${steps === 6 ? "" : "s"}`;
  const occupancy = item.feature_configuration?.startsWith("E_") ? "" : ` · ${FEATURE_NAMES[item.feature_configuration?.charAt(0)] ?? "other inputs"}`;
  return `${buildingName(item.building_id)} · up to ${ahead} ahead${occupancy}${item.model_name === "lightgbm" ? "" : ` · ${modelName(item.model_name)}`}`;
}

/** Turns "energy_wh_lag_3" into "Energy, 30 min before". */
export function inputLabel(name: string) {
  const clock: Record<string, string> = { hour: "Time of day", dow: "Day of week", month: "Time of year" };
  name = name.replace(/(hour|dow|month)_(?:sin|cos)/, (_, unit: string) => clock[unit]);
  const words = (text: string) =>
    text.replace("energy_wh", "energy").replace("temperature_c", "temperature").replace("humidity_pct", "humidity").replaceAll("_", " ");
  const capital = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
  const past = name.match(/^(.*)_lag_(\d+)$/);
  if (past) return `${capital(words(past[1]))}, ${past[2] === "0" ? "latest" : `${Number(past[2]) * 10} min before`}`;
  const next = name.match(/^(?:future_)?(.*)_h(\d+)$/);
  if (next) return `${capital(words(next[1]))}, ${Number(next[2]) * 10} min ahead`;
  return capital(words(name));
}

function useUsableModels(experiments: Experiment[]) {
  const usable = experiments.filter((item) => item.model_usable).sort((a, b) => modelLabel(a).localeCompare(modelLabel(b)));
  const [selected, setSelected] = useState("");
  const first = usable[0]?.experiment_id;
  useEffect(() => { if (!selected && first) setSelected(first); }, [selected, first]);
  // Two runs can share a description, for example with different seeds; add the ID then.
  const labels = new Map(usable.map((item) => {
    const label = modelLabel(item);
    const repeated = usable.filter((other) => modelLabel(other) === label).length > 1;
    return [item.experiment_id, repeated ? `${label} · ${item.experiment_id.slice(0, 4)}` : label];
  }));
  return { labels, usable, selected, setSelected, model: usable.find((item) => item.experiment_id === selected) };
}

function Bars({ title, note, rows }: { title: string; note: string; rows: { name: string; value: number }[] }) {
  const largest = Math.max(...rows.map((row) => Math.abs(row.value)), 1e-9);
  return (
    <div className="panel">
      <h3>{title}</h3>
      <p className="panel-note">{note}</p>
      {rows.length === 0 ? <p className="panel-note">Not available for this model.</p> : (
        <table><tbody>
          {rows.map((row) => (
            <tr key={row.name}>
              <td className="bar-name">{row.name}</td>
              <td><div className="bar" style={{ width: `${(100 * Math.max(row.value, 0)) / largest}%` }} /></td>
              <td className="bar-value">{row.value.toFixed(1)} Wh</td>
            </tr>
          ))}
        </tbody></table>
      )}
    </div>
  );
}

export function ExplainabilityPage({ experiments }: { experiments: Experiment[] }) {
  const { labels, usable, selected, setSelected, model } = useUsableModels(experiments);
  const [step, setStep] = useState(1);
  const [result, setResult] = useState<any>(null);
  const [status, setStatus] = useState("");
  const steps = model?.metadata?.forecast_horizon_steps ?? 1;
  const load = async () => {
    setStatus("Calculating…");
    setResult(null);
    try { setResult(await api.explanation(selected, Math.min(step, steps))); setStatus(""); }
    catch (reason) { setStatus(message(reason, "Explanation failed")); }
  };
  // Clock inputs are stored as a sine and a cosine; show each pair as one input.
  const totals = new Map<string, number>();
  for (const row of result?.shap ?? []) totals.set(inputLabel(row.feature), (totals.get(inputLabel(row.feature)) ?? 0) + row.mean_abs_shap);
  const top = Array.from(totals, ([name, value]) => ({ name, value })).sort((a, b) => b.value - a.value).slice(0, TOP);
  return (
    <div className="page-stack">
      <h2>What does the model rely on?</h2>
      <div className="notice-line">Demonstration models trained on August–September 2016, separate from the final study. They describe the model, not cause and effect.</div>
      <div className="control-panel">
        <label>Model<select value={selected} onChange={(event) => { setSelected(event.target.value); setStep(1); setResult(null); }}>
          {usable.length === 0 && <option value="">No usable model</option>}
          {usable.map((item) => <option key={item.experiment_id} value={item.experiment_id}>{labels.get(item.experiment_id)}</option>)}
        </select></label>
        <label>Forecast time<select value={step} onChange={(event) => { setStep(Number(event.target.value)); setResult(null); }}>
          {Array.from({ length: steps }, (_, index) => <option key={index} value={index + 1}>{(index + 1) * 10} minutes ahead</option>)}
        </select></label>
        <button className="primary-button" disabled={!selected} onClick={() => void load()}>Explain model</button>
      </div>
      {status && <div className="notice-line" role="status">{status}</div>}
      {result && <>
        <Bars title="Groups of inputs" note={`Rise in average error when a whole group is shuffled, over ${result.sample_rows} test readings. Zero or less is shown without a bar.`}
          rows={(result.groups ?? []).map((row: any) => ({ name: inputLabel(row.group), value: Number(row.permutation_mae_increase) })).sort((a: any, b: any) => b.value - a.value)} />
        <Bars title={`Top ${TOP} single inputs`} note="Average size of each input's effect on the forecast (SHAP). The two parts of each clock input are added together. It does not show whether the effect is up or down."
          rows={top} />
        {result.limitations?.map((note: string) => <div className="notice-line" key={note}>{note}</div>)}
      </>}
    </div>
  );
}

export function ScenarioPage({ experiments }: { experiments: Experiment[] }) {
  const { labels, usable, selected, setSelected } = useUsableModels(experiments);
  const [occupancy, setOccupancy] = useState(0);
  const [temperature, setTemperature] = useState(0);
  const [humidity, setHumidity] = useState(0);
  const [workingDay, setWorkingDay] = useState("");
  const [result, setResult] = useState<ScenarioResult | null>(null);
  const [status, setStatus] = useState("");
  const change = (apply: () => void) => { apply(); setResult(null); };
  const run = async () => {
    setStatus("Calculating…");
    try {
      setResult(await api.scenario({ experiment_id: selected, occupancy_multiplier: 1 + occupancy / 100, temperature_delta_c: temperature, humidity_delta_pct: humidity, working_day_override: workingDay === "" ? undefined : Number(workingDay) }));
      setStatus("");
    } catch (reason) { setResult(null); setStatus(message(reason, "Scenario failed")); }
  };
  const last = (result?.mean_baseline.length ?? 1) - 1;
  const before = result?.mean_baseline[last] ?? 0;
  const after = result?.mean_scenario[last] ?? 0;
  return (
    <div className="page-stack">
      <h2>What if conditions changed?</h2>
      <div className="notice-line">Shows how a demonstration model's forecast responds. It is not an estimate of real energy savings.</div>
      <div className="two-column-grid">
        <div className="panel">
          <label>Model<select value={selected} onChange={(event) => change(() => setSelected(event.target.value))}>
            {usable.length === 0 && <option value="">No usable model</option>}
            {usable.map((item) => <option key={item.experiment_id} value={item.experiment_id}>{labels.get(item.experiment_id)}</option>)}
          </select></label>
          <label className="range-label"><span>Predicted occupancy <strong>{signed(occupancy, 0)}%</strong></span><input type="range" min={-50} max={100} value={occupancy} onChange={(event) => change(() => setOccupancy(Number(event.target.value)))} /></label>
          <label className="range-label"><span>Temperature <strong>{signed(temperature, 0)}°C</strong></span><input type="range" min={-10} max={10} value={temperature} onChange={(event) => change(() => setTemperature(Number(event.target.value)))} /></label>
          <label className="range-label"><span>Humidity <strong>{signed(humidity, 0)} points</strong></span><input type="range" min={-30} max={30} value={humidity} onChange={(event) => change(() => setHumidity(Number(event.target.value)))} /></label>
          <label>Type of day<select value={workingDay} onChange={(event) => change(() => setWorkingDay(event.target.value))}><option value="">As in the calendar</option><option value="1">Working day</option><option value="0">Non-working day</option></select></label>
          <button className="primary-button" disabled={!selected} onClick={() => void run()}>Run scenario</button>
          {status && <div className="notice-line" role="status">{status}</div>}
        </div>
        <div className="panel scenario-result">
          <span className="card-label">CHANGE IN FORECAST</span>
          {result ? <>
            <strong>{before ? `${signed((100 * (after - before)) / before)}%` : `${signed(after - before)} Wh`}</strong>
            <p>Average forecast goes from {before.toFixed(0)} to {after.toFixed(0)} Wh per 10 minutes, over {result.sample_rows} readings spread across the test days.</p>
          </> : <><strong>—</strong><p>Choose the changes, then run the scenario.</p></>}
        </div>
      </div>
    </div>
  );
}

export function StudyTransfer() {
  const [scores, setScores] = useState<TransferScore[] | null>(null);
  const [status, setStatus] = useState("Loading results…");
  const [occupancy, setOccupancy] = useState(false);
  useEffect(() => {
    api.study().then(
      (study) => { setScores(study.transfer ?? null); setStatus(study.transfer ? "" : "The final study has no unseen-building results yet."); },
      (reason) => setStatus(message(reason, "Could not load the study")),
    );
  }, []);
  if (!scores) return <div className="notice-line" role="status">{status}</div>;
  const mean = (horizon: string, days: number, setting: string) => {
    const rows = scores.filter((row) => row.horizon === horizon && row.days === days && row.setting === setting && row.occupancy === occupancy);
    return rows.length ? rows.reduce((sum, row) => sum + row.mae_ratio, 0) / rows.length : undefined;
  };
  const cell = (value: number | undefined, key: string) => <td key={key} className={value !== undefined && value < 1 ? "better" : ""}>{value === undefined ? "—" : value.toFixed(2)}</td>;
  const buildings = Array.from(new Set(scores.map((row) => row.building)));
  return <>
    <h2>Do the models work on a building they have not seen?</h2>
    <div className="notice-line">Final test results. Error divided by the best simple rule: below 1.00 (green) beats the rule.</div>
    <div className="toolbar"><label>Inputs<select value={String(occupancy)} onChange={(event) => setOccupancy(event.target.value === "true")}><option value="false">Energy, weather and calendar</option><option value="true">With predicted occupancy</option></select></label></div>
    <div className="panel table-wrap">
      <h3>By days of data from the new building</h3>
      <table>
        <thead><tr><th>Ahead</th>{DAYS.map((days) => <th key={days}>{days === 0 ? "None" : `${days} day${days === 1 ? "" : "s"}`}</th>)}<th>Local model only, 30 days</th></tr></thead>
        <tbody>{HORIZONS.map((horizon) => <tr key={horizon}><td>{horizon}</td>{DAYS.map((days) => cell(mean(horizon, days, days === 0 ? "zero_shot" : "few_shot"), String(days)))}{cell(mean(horizon, 30, "local_only"), "local")}</tr>)}</tbody>
      </table>
    </div>
    <div className="panel table-wrap">
      <h3>By building, with no data from it</h3>
      <table>
        <thead><tr><th>Ahead</th>{buildings.map((id) => <th key={id}>{buildingName(id)}</th>)}</tr></thead>
        <tbody>{HORIZONS.map((horizon) => <tr key={horizon}><td>{horizon}</td>{buildings.map((id) => cell(scores.find((row) => row.building === id && row.horizon === horizon && row.days === 0 && row.occupancy === occupancy)?.mae_ratio, id))}</tr>)}</tbody>
      </table>
    </div>
  </>;
}
