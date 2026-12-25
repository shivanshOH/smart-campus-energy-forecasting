import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";

function response(payload: unknown, ok = true) {
  return {
    ok,
    json: async () => payload,
    text: async () => JSON.stringify(payload),
  } as Response;
}

describe("dashboard interactions", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const path = String(input);
        if (path === "/api/health") return response({ status: "ok", environment: "test", version: "0.1.0" });
        if (path === "/api/datasets") return response([]);
        if (path === "/api/buildings") return response([{ building_id: "academic", name: "Academic", category: "academic", datasets: ["i_blend"] }]);
        if (path === "/api/experiments") return response([]);
        if (path === "/api/jobs/job-1") return response({ job_id: "job-1", status: "completed", result: {} });
        if (init?.method === "POST" && ["/api/energy/predict", "/api/experiments/probabilistic", "/api/experiments/robustness", "/api/experiments/transfer"].includes(path)) return response({ job_id: "job-1", status: "queued", message: "queued" });
        if (init?.method === "POST" && path === "/api/datasets/audit") return response({ research_ready: false, coverage_by_kind: {} });
        return response({ detail: `Unhandled test request: ${path}` }, false);
      }),
    );
  });

  it("submits an energy forecast with explicit measurement semantics", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: /Energy forecasting/ }));
    fireEvent.click(screen.getByRole("button", { name: /Generate forecast/ }));
    await waitFor(() => {
      const calls = vi.mocked(fetch).mock.calls;
      const call = calls.find(([input]) => String(input) === "/api/energy/predict");
      expect(call).toBeDefined();
      const body = JSON.parse(String(call?.[1]?.body));
      expect(body.energy_measurement.source_unit).toBe("W");
      expect(body.energy_measurement.semantics).toBe("instantaneous_power");
      expect(body.energy_measurement.expected_interval_minutes).toBe(1);
      expect(body.energy_measurement.irregular_interval_policy).toBe("use_actual_interval");
      expect(body.model_name).toBe("lightgbm");
      expect(body.lookback_hours).toBe(3);
    });
  });

  it("routes quantile forecasts through the probabilistic experiment endpoint", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: /Energy forecasting/ }));
    fireEvent.change(screen.getByLabelText("Model"), { target: { value: "quantile_direct" } });
    fireEvent.click(screen.getByRole("button", { name: /Generate forecast/ }));
    await waitFor(() => expect(vi.mocked(fetch).mock.calls.some(([input]) => String(input) === "/api/experiments/probabilistic")).toBe(true));
    expect(vi.mocked(fetch).mock.calls.some(([input]) => String(input) === "/api/energy/predict")).toBe(false);
  });

  it("submits weather robustness with weather features and no occupancy corruption", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: /Robustness/ }));
    fireEvent.change(screen.getByLabelText("Corruption experiment"), { target: { value: "weather" } });
    fireEvent.click(screen.getByRole("button", { name: /Run robustness experiment/ }));
    await waitFor(() => {
      const call = vi.mocked(fetch).mock.calls.find(([input]) => String(input) === "/api/experiments/robustness");
      expect(call).toBeDefined();
      const body = JSON.parse(String(call?.[1]?.body));
      expect(body.feature_configuration).toBe("C_energy_weather_calendar");
      expect(body.building_id).toBe("academic");
      expect(body.occupancy_missing_percent).toBe(0);
      expect(body.weather_missing_percent).toBe(10);
    });
  });

  it("shows zero completed folds before a transfer run", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: /Cross-building/ }));
    const label = screen.getByText("Completed target folds");
    expect(label.parentElement?.textContent).toContain("0");
    expect(label.parentElement?.textContent).toContain("7 planned");
  });

  it("counts completed folds within the selected saved suite", async () => {
    const originalFetch = vi.mocked(fetch).getMockImplementation()!;
    vi.mocked(fetch).mockImplementation(async (input, init) => {
      if (String(input) === "/api/experiments") return response([
        { experiment_id: "a1", dataset_id: "fixture", model_name: "transfer_random_forest", status: "completed", building_id: "A", metrics: {}, metadata: { model_architecture: { transfer_suite_id: "suite-a" } } },
        { experiment_id: "a2", dataset_id: "fixture", model_name: "transfer_random_forest", status: "completed", building_id: "B", metrics: {}, metadata: { model_architecture: { transfer_suite_id: "suite-a" } } },
        { experiment_id: "b1", dataset_id: "fixture", model_name: "transfer_random_forest", status: "completed", building_id: "C", metrics: {}, metadata: { model_architecture: { transfer_suite_id: "suite-b" } } },
      ]);
      return originalFetch(input, init);
    });
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: /Cross-building/ }));
    await waitFor(() => expect(screen.getByText("Completed target folds").parentElement?.textContent).toContain("2"));
    expect(screen.getByText("Saved transfer runs").parentElement?.textContent).toContain("2");
    fireEvent.change(screen.getByLabelText("Saved suite"), { target: { value: "suite-b" } });
    expect(screen.getByText("Completed target folds").parentElement?.textContent).toContain("1");
  });

  it("compares persisted point and quantile metrics within one compatible cohort", async () => {
    const originalFetch = vi.mocked(fetch).getMockImplementation()!;
    const metadata = { dataset_version: "fixture-v1", target_unit: "Wh", forecast_horizon_steps: 1, test_period: { start: "2024-01-01" }, model_architecture: { evaluation_sample_hash: "fixture-cohort" } };
    vi.mocked(fetch).mockImplementation(async (input, init) => {
      if (String(input) === "/api/experiments") return response([
        { experiment_id: "q", dataset_id: "fixture", model_name: "quantile_direct_conformal", status: "completed", building_id: "A", feature_configuration: "A", metrics: { horizon_1_p50_mae: 1 }, metadata },
        { experiment_id: "p", dataset_id: "fixture", model_name: "random_forest", status: "completed", building_id: "A", feature_configuration: "A", metrics: { horizon_1_mae: 2 }, metadata },
        { experiment_id: "o", dataset_id: "fixture", model_name: "seasonal_naive_occupancy", status: "completed", building_id: "A", feature_configuration: "occupancy_forecast", metrics: { horizon_1_mae: 99999 }, metadata: { ...metadata, target_unit: "occupancy_count" } },
      ]);
      if (String(input).endsWith("/forecasts")) return response([]);
      return originalFetch(input, init);
    });
    render(<App />);
    expect(await screen.findByText("1.000")).toBeTruthy();
    expect(screen.getByText("2.000")).toBeTruthy();
    expect(screen.queryByText("99999.000")).toBeNull();
  });

  it("runs the dataset audit control and reports the result", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: /Dataset explorer/ }));
    fireEvent.click(screen.getByRole("button", { name: /Audit dataset/ }));
    expect(await screen.findByText(/energy semantics still need resolution/i)).toBeTruthy();
  });

  it("labels validation results as not final and lists alerts", async () => {
    const original = vi.mocked(fetch).getMockImplementation()!;
    const perHorizon = Object.fromEntries(["10m", "1h", "6h", "24h"].map((h) => [h, { model: "ridge", estimator: "E2" }]));
    const primary = [{ horizon: "1h", model: "ridge", baseline: "C", candidate: "E2", mean_change_percent: 1.25, buildings_improved: 2, buildings: 7, sign_flip_p: 0.5, holm_p: 1 }];
    const alerts = [{ start: "2017-10-01T00:00:00+00:00", end: "2017-10-01T00:20:00+00:00", readings: 3, direction: "higher than expected" }];
    vi.mocked(fetch).mockImplementation(async (input, init) =>
      String(input) === "/api/study"
        ? response({ selection: { per_horizon: perHorizon }, validation: { mean_mae_ratio_to_best_naive: { "1h/ridge/C": 0.9 }, primary, comparisons: primary, quantiles: [{ building: "acb", horizon: "10m", features: "C", calibrated: {}, alerts }] }, test: null })
        : original(input, init),
    );
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: /Study results/ }));
    expect(await screen.findByText(/these are not final/)).toBeTruthy();
    expect(screen.getByText("2 of 7")).toBeTruthy();
    expect(screen.getByText("-10.0%")).toBeTruthy();
    expect(screen.getByText("+1.3%")).toBeTruthy();
    expect(screen.getByText("higher than expected")).toBeTruthy();
  });
});
