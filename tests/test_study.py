"""Safeguards of the two-stage occupancy study."""

import json

import numpy as np
import pandas as pd
import pytest

from campus_forecast import study
from campus_forecast.exceptions import DataValidationError


def partition(rows=400, steps=6, building="acb", seed=0):
    rng = np.random.default_rng(seed)
    total = rows + study.LOOKBACK + steps
    series = {
        name: rng.normal(100, 10, total)
        for name in ("energy", "occupancy", *study.WEATHER, *study.CALENDAR)
    }
    ends = np.arange(study.LOOKBACK - 1, study.LOOKBACK - 1 + rows)
    back = ends[:, None] - np.arange(study.LOOKBACK)
    ahead = ends[:, None] + np.arange(1, steps + 1)
    history = {k: v[back].astype(np.float32) for k, v in series.items()}
    future = {k: series[k][ahead].astype(np.float32) for k in study.CALENDAR}
    future |= study.occupancy_forecasts(history["occupancy"], steps)
    future["F"] = series["occupancy"][ahead].astype(np.float32)
    times = pd.date_range("2024-01-01", periods=total, freq="10min", tz="UTC")
    return study.Partition(
        building, history, future, series["energy"][ends + steps], times[ends], times[ends + steps]
    ), series


@pytest.mark.parametrize("steps", [1, 6, 36, 144])
def test_occupancy_estimators_use_yesterday_and_latest_value(steps):
    part, series = partition(rows=20, steps=steps)
    end = study.LOOKBACK - 1
    targets = np.arange(end + 1, end + 1 + steps)
    np.testing.assert_allclose(part.future["E1"][0], series["occupancy"][targets - 144], rtol=1e-6)
    np.testing.assert_allclose(part.future["E2"][0], series["occupancy"][end], rtol=1e-6)
    assert (targets - 144 <= end).all()


@pytest.mark.parametrize("steps", [1, 144])
def test_naive_energy_baselines(steps):
    part, series = partition(rows=20, steps=steps)
    options = {"seed": 1, "threads": 1}
    latest = study.fit_predict("persistence", part, part, "A", **options)
    daily = study.fit_predict("seasonal_naive", part, part, "A", **options)
    end = study.LOOKBACK - 1
    assert latest[0] == pytest.approx(series["energy"][end], rel=1e-6)
    assert daily[0] == pytest.approx(series["energy"][end + steps - 144], rel=1e-6)


def test_only_the_oracle_set_reads_actual_future_occupancy():
    part, _ = partition()
    before = {name: part.features(name) for name in study.FEATURE_SETS}
    part.future["F"] = part.future["F"] + 1000
    changed = [n for n in before if not np.array_equal(before[n], part.features(n))]
    assert changed == ["F"]


def test_test_rows_are_locked_until_selection_is_frozen(tmp_path):
    with pytest.raises(DataValidationError, match="locked"):
        study.require_ready(tmp_path)
    (tmp_path / "selection.json").write_text('{"status": "draft"}')
    with pytest.raises(DataValidationError, match="locked"):
        study.require_ready(tmp_path)


def test_partition_round_trip_and_resume(tmp_path):
    part, _ = partition()
    for split in ("train", "validation"):
        study.save_partition(study.table_path(tmp_path, "acb", "1h", split), part)
    loaded = study.load_partition(tmp_path, "acb", "1h", "train")
    np.testing.assert_array_equal(loaded.features("D"), part.features("D"))
    assert loaded.issue.equals(part.issue.as_unit("ns"))
    arguments = (str(tmp_path), "acb", "1h", ("persistence", "ridge"), ("A", "C"), (17,))
    assert len(study.run_group(*arguments, "validation", 1)) == 3
    assert study.run_group(*arguments, "validation", 1) == []


def test_early_stopping_rows_do_not_overlap_training():
    fitting, stopping = study.split_for_stopping(partition(steps=36)[0])
    assert fitting.target_time.max() <= stopping.issue.min()


def test_transfer_excludes_target_labels_and_respects_the_day_budget(tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    import lightgbm

    monkeypatch.setattr(study, "BUILDINGS", ("acb", "bh"))
    monkeypatch.setattr(study, "ADAPTATION_DAYS", (1,))
    for index, building in enumerate(("acb", "bh")):
        for split in ("train", "validation"):
            part, _ = partition(building=building, seed=index)
            study.save_partition(study.table_path(tmp_path, building, "1h", split), part)
    fitted = []
    original = lightgbm.LGBMRegressor.fit
    monkeypatch.setattr(
        lightgbm.LGBMRegressor,
        "fit",
        lambda self, x, y, **kw: (fitted.append(len(y)), original(self, x, y, **kw))[1],
    )
    study.run_transfer_group(str(tmp_path), "acb", "1h", ("C",), "validation", 1)
    assert fitted == [400, 400 + 144, 144]


def test_sign_flip_test_is_exact_over_buildings():
    assert study.sign_flip_p([1.0] * 7) == pytest.approx(2 / 128)
    assert study.sign_flip_p([1, -1, 1, -1]) == 1.0


def scores_table(split="validation"):
    rows = []
    for building in study.BUILDINGS:
        for horizon in study.HORIZON_STEPS:
            shared = {"building": building, "horizon": horizon, "seed": 17, "split": split}
            for model, value in (("persistence", 10.0), ("seasonal_naive", 20.0)):
                rows.append({**shared, "model": model, "features": "none", "mae": value})
            for model in study.LEARNED_MODELS:
                for name in ("C", "E1", "E2", "F"):
                    # F is far better, but an oracle must never be selected.
                    value = {"C": 8.0, "E1": 7.0, "E2": 7.5, "F": 0.1}[name]
                    value += 0 if model == "ridge" else 1
                    rows.append({**shared, "model": model, "features": name, "mae": value})
    return pd.DataFrame(rows)


def test_selection_follows_the_written_rules_and_ignores_the_oracle():
    chosen = study.choose(scores_table())
    assert {(c["model"], c["estimator"]) for c in chosen.values()} == {("ridge", "E1")}
    assert chosen["1h"]["model_ratios_on_C"]["ridge"] == pytest.approx(0.8)


def test_selection_rejects_test_scores_and_incomplete_results():
    with pytest.raises(DataValidationError, match="validation"):
        study.choose(scores_table("test"))
    with pytest.raises(Exception, match="missing"):
        study.choose(scores_table().iloc[:-20])


def test_test_rows_stay_locked_until_every_study_is_rehearsed(tmp_path):
    table = scores_table()
    selection = {"status": "frozen", "per_horizon": study.choose(table)}
    (tmp_path / "selection.json").write_text(json.dumps(selection))
    for row in table.to_dict("records"):
        key = "-".join(str(row[k]) for k in ("building", "horizon", "model", "features", "seed"))
        study.json_dump(row, tmp_path / "validation" / f"{key}.json")
    with pytest.raises(DataValidationError, match="results missing"):
        study.require_ready(tmp_path)
    for folder, names in study.expected_results(selection, "validation").items():
        for name in names:
            path = tmp_path / folder / f"{name}.json"
            if not path.exists():
                building, horizon, model, features, seed = (name.split("-") + [""] * 5)[:5]
                study.json_dump(
                    {"building": building, "horizon": horizon, "model": model,
                     "features": features, "seed": 17, "split": "validation", "mae": 9.0,
                     "days": 0, "scores": {"zero_shot": {"mae": 9.0}}},
                    path,
                )  # fmt: skip
    assert study.require_ready(tmp_path)["status"] == "frozen"
    for path in (tmp_path / "transfer-validation").glob("*-1h-*.json"):
        row = json.loads(path.read_text())
        study.json_dump({**row, "scores": {"zero_shot": {"mae": 400.0}}}, path)
    with pytest.raises(DataValidationError, match="times the naive error"):
        study.require_ready(tmp_path)


def test_holm_adjustment():
    assert study.holm([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])


def test_comparison_reports_direction_and_summarizes_each_horizon(tmp_path):
    part, _ = partition()
    for horizon, candidate in (("10m", "E2"), ("1h", "E1")):
        for building in study.BUILDINGS:
            for model, name, error in (
                ("persistence", "none", 4), ("ridge", "C", 2), ("ridge", candidate, 1),
            ):  # fmt: skip
                row = {"building": building, "horizon": horizon, "model": model,
                       "features": name, "seed": 17, "split": "validation"}  # fmt: skip
                key = f"{building}/{horizon}/{model}/{name}/17"
                study.save_scores(
                    study.result_stem(tmp_path, "validation", key), row, part, part.target + error
                )
    found = study.summarize_stage(tmp_path, "validation")["comparisons"]
    assert {(c["horizon"], c["candidate"]) for c in found} == {("10m", "E2"), ("1h", "E1")}
    for row in found:
        assert row["mean_change_percent"] == pytest.approx(-50)
        assert row["buildings_improved"] == 7
        assert row["per_building"][0]["paired"]["block_days"] == 1


@pytest.mark.parametrize("change", [True, False])
def test_nearly_switched_off_days_cannot_dominate_a_pooled_fit(change):
    part, _ = partition()
    part.history["energy"][:50] = 0.0
    rows = study._relative(part, "C", change)
    assert np.abs(rows["y"][:50]).max() > 50
    # Weighted error equals Wh error up to one constant for the whole building.
    in_wh = rows["y"] * rows["scale"] + rows["base"]
    np.testing.assert_allclose(in_wh, part.target)
    np.testing.assert_allclose(
        rows["weight"] * rows["y"] ** 2,
        ((part.target - rows["base"]) / rows["scale"].mean()) ** 2,
    )
