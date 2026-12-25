import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import type { Experiment } from "./api";
import { ExplainabilityPage, inputLabel, ScenarioPage, StudyTransfer } from "./ModelPages";

const model = (id: string, building: string, usable: boolean) =>
  ({ experiment_id: id, building_id: building, model_name: "lightgbm", feature_configuration: "E_predicted_occupancy", model_usable: usable, metadata: { forecast_horizon_steps: 6 } }) as unknown as Experiment;
const models = [model("old", "bh", false), model("new", "acb", true)];
const reply = (payload: unknown) => vi.fn(async (_input: RequestInfo | URL, _init?: RequestInit) => ({ ok: true, json: async () => payload, text: async () => "" }) as Response);

beforeEach(() => vi.unstubAllGlobals());

it("names inputs in plain words", () => {
  expect(inputLabel("energy_wh_lag_0")).toBe("Energy, latest");
  expect(inputLabel("hour_sin_lag_3")).toBe("Time of day, 30 min before");
  expect(inputLabel("future_occupancy_h6")).toBe("Occupancy, 60 min ahead");
});

it("offers only usable models and shows the explanation", async () => {
  vi.stubGlobal("fetch", reply({ sample_rows: 64, limitations: [], groups: [{ group: "historical_energy", permutation_mae_increase: 12 }], shap: [{ feature: "energy_wh_lag_0", mean_abs_shap: 7 }, { feature: "hour_sin_lag_0", mean_abs_shap: 2 }, { feature: "hour_cos_lag_0", mean_abs_shap: 1 }] }));
  render(<ExplainabilityPage experiments={models} />);
  expect(screen.queryByText(/Boys hostel/)).toBeNull();
  await waitFor(() => expect((screen.getByLabelText("Model") as HTMLSelectElement).value).toBe("new"));
  fireEvent.click(screen.getByRole("button", { name: "Explain model" }));
  expect(await screen.findByText("Historical energy")).toBeTruthy();
  expect(screen.getByText("7.0 Wh")).toBeTruthy();
  expect(screen.getAllByText("Time of day, latest")).toHaveLength(1);
  expect(screen.getByText("3.0 Wh")).toBeTruthy();
});

it("reports a scenario as a percentage change and clears it when inputs change", async () => {
  const fetchMock = reply({ sample_rows: 64, mean_baseline: [100, 200], mean_scenario: [100, 210] });
  vi.stubGlobal("fetch", fetchMock);
  render(<ScenarioPage experiments={models} />);
  await waitFor(() => expect((screen.getByLabelText("Model") as HTMLSelectElement).value).toBe("new"));
  fireEvent.change(screen.getByLabelText(/Predicted occupancy/), { target: { value: "50" } });
  fireEvent.click(screen.getByRole("button", { name: "Run scenario" }));
  expect(await screen.findByText("+5.0%")).toBeTruthy();
  expect(JSON.parse(String(fetchMock.mock.calls[0][1]?.body)).occupancy_multiplier).toBe(1.5);
  fireEvent.change(screen.getByLabelText(/Temperature/), { target: { value: "3" } });
  expect(screen.queryByText("+5.0%")).toBeNull();
});

it("averages the final unseen-building results", async () => {
  const row = { horizon: "1h", days: 0, setting: "zero_shot", occupancy: false };
  vi.stubGlobal("fetch", reply({ transfer: [{ ...row, building: "acb", mae_ratio: 0.8 }, { ...row, building: "bh", mae_ratio: 1.1 }] }));
  render(<StudyTransfer />);
  expect(await screen.findByText("0.95")).toBeTruthy();
  expect(screen.getByText("Boys hostel")).toBeTruthy();
});
