import { useEffect, useState } from "react";
import { api, type Study } from "./api";
import { buildingName, modelName } from "./ModelPages";

const horizons = ["10m", "1h", "6h", "24h"];
const signed = (value: number) => `${value > 0 ? "+" : ""}${value.toFixed(1)}%`;

/** Read-only view of the saved study. Missing stages stay visibly missing. */
export function StudyPage() {
  const [study, setStudy] = useState<Study | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api.study().then(setStudy, (reason) => setError(reason instanceof Error ? reason.message : "Could not load the study"));
  }, []);

  if (error) return <div className="notice-line" role="alert">{error}</div>;
  if (!study) return <div className="notice-line">Loading study results…</div>;
  const stage = study.test ?? study.validation;
  if (!study.selection || !stage) return <div className="notice-line">The study has no saved results yet.</div>;

  const alerts = (stage.quantiles ?? [])
    .filter((row) => row.horizon === "10m" && row.features === "C")
    .flatMap((row) => (row.alerts ?? []).map((alert) => ({ building: row.building, ...alert })))
    .sort((a, b) => b.start.localeCompare(a.start));

  return (
    <div className="page-stack">
      <h2>Does occupancy improve the forecast?</h2>
      <div className="notice-line">
        {study.test
          ? "Final test results. Choices were frozen before the test period was opened."
          : "Validation results only. The test period has not been opened, so these are not final."}
      </div>
      <div className="panel">
        <table className="data-table">
          <caption>Forecast error by horizon, averaged over seven buildings</caption>
          <thead><tr><th>Ahead</th><th>Model</th><th>Error vs best simple rule</th><th>Change with predicted occupancy</th><th>Buildings improved</th><th>Adjusted p</th></tr></thead>
          <tbody>
            {horizons.map((horizon) => {
              const choice = study.selection!.per_horizon[horizon];
              const ratio = stage.mean_mae_ratio_to_best_naive[`${horizon}/${choice.model}/C`];
              const row = stage.primary?.find((item) => item.horizon === horizon);
              return (
                <tr key={horizon}>
                  <td>{horizon}</td>
                  <td>{modelName(choice.model)}</td>
                  <td>{ratio === undefined ? "—" : signed((ratio - 1) * 100)}</td>
                  <td>{row ? signed(row.mean_change_percent) : "—"}</td>
                  <td>{row ? `${row.buildings_improved} of ${row.buildings}` : "—"}</td>
                  <td>{row?.holm_p === undefined ? "—" : row.holm_p.toFixed(3)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        <p>Negative percentages mean lower error; positive mean higher error.</p>
        {study.test && <p>The occupancy changes are not statistically significant. Nine of the 14 test days fell in the October break, when buildings used less energy than the models expected.</p>}
      </div>
      <h2>Unusual consumption alerts</h2>
      <div className="panel">
        <p>{alerts.length} alerts. Each marks at least three readings in a row outside the forecast interval. An alert shows unusual use, not a confirmed fault.</p>
        {alerts.length > 0 && (
          <table className="data-table">
            <thead><tr><th>Building</th><th>Start</th><th>Readings</th><th>Direction</th></tr></thead>
            <tbody>
              {alerts.slice(0, 50).map((alert) => (
                <tr key={`${alert.building}-${alert.start}`}>
                  <td>{buildingName(alert.building)}</td>
                  <td>{new Date(alert.start).toLocaleString("en-IN", { timeZone: "Asia/Kolkata" })}</td>
                  <td>{alert.readings}</td>
                  <td>{alert.direction}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
