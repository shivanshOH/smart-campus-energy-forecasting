"""Uncertainty, robustness and explanation studies on the matched study rows.

All three take the evaluation split as an argument, so the exact code that scores the
test period is rehearsed on validation data first.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from campus_forecast.evaluation.metrics import evaluate_point, evaluate_probabilistic
from campus_forecast.models.probabilistic import ConformalIntervalCalibrator
from campus_forecast.study import (
    CALENDAR,
    LOOKBACK,
    SEEDS,
    WEATHER,
    Partition,
    fit_predict,
    load_partition,
    occupancy_forecasts,
    result_stem,
    split_for_stopping,
)
from campus_forecast.utils import json_dump, stable_hash

STEP_NS = 600 * 10**9
QUANTILES = (0.1, 0.5, 0.9)
MISSING_PERCENT = (5, 10, 20, 30)
OUTAGE_HOURS = (6, 24)
OCCUPANCY_NOISE = 5.0
ALERT_READINGS = 3


def concatenate(parts: list[Partition]) -> Partition:
    first = parts[0]
    return Partition(
        first.building,
        {k: np.concatenate([p.history[k] for p in parts]) for k in first.history},
        {k: np.concatenate([p.future[k] for p in parts]) for k in first.future},
        np.concatenate([p.target for p in parts]),
        first.issue.append([p.issue for p in parts[1:]]),
        first.target_time.append([p.target_time for p in parts[1:]]),
    )


def find_alerts(times, target, lower, upper, *, minimum_readings: int = ALERT_READINGS) -> list:
    """Flag runs of consecutive readings on one side of the calibrated interval.

    An alert means "unusual compared with the forecast". It does not identify a cause.
    """
    times = pd.DatetimeIndex(times)
    side = np.where(target > upper, 1, np.where(target < lower, -1, 0))
    new_run = np.ones(len(side), dtype=bool)
    new_run[1:] = (side[1:] != side[:-1]) | (np.diff(times.as_unit("ns").asi8) != STEP_NS)
    alerts = []
    for members in np.split(np.arange(len(side)), np.flatnonzero(new_run)[1:]):
        if len(members) >= minimum_readings and side[members[0]]:
            alerts.append(
                {
                    "start": times[members[0]].isoformat(),
                    "end": times[members[-1]].isoformat(),
                    "readings": len(members),
                    "direction": (
                        "higher than expected" if side[members[0]] > 0 else "lower than expected"
                    ),
                }
            )
    return alerts


def run_quantiles(root: str, building: str, horizon: str, sets: tuple[str, ...],
                  split: str, threads: int) -> list:  # fmt: skip
    """P10/P50/P90 with an 80% interval calibrated on rows never used for fitting.

    Validation scoring calibrates on the last fifth of training; test scoring
    calibrates on the validation period.
    """
    from lightgbm import LGBMRegressor

    root, done = Path(root), []
    train = load_partition(root, building, horizon, "train")
    evaluate = load_partition(root, building, horizon, split)
    if split == "validation":
        train, calibration = split_for_stopping(train)
    else:
        calibration = load_partition(root, building, horizon, "validation")
    for name in sets:
        stem = result_stem(root, f"quantiles-{split}", f"{building}/{horizon}/{name}")
        if stem.with_suffix(".json").exists():
            continue
        stem.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        x = train.features(name)
        inner, outer = calibration.features(name), evaluate.features(name)
        latest = [p.history["energy"][:, 0].astype(float) for p in (train, calibration, evaluate)]
        held, raw = [], []
        for quantile in QUANTILES:
            # Quantiles of the change from the latest reading, returned to Wh.
            model = LGBMRegressor(
                objective="quantile", alpha=quantile, n_estimators=100, learning_rate=0.05,
                num_leaves=31, random_state=SEEDS[0], verbosity=-1, n_jobs=threads,
                deterministic=True, force_col_wise=True,
            ).fit(x, train.target - latest[0])  # fmt: skip
            held.append(model.booster_.predict(inner) + latest[1])
            raw.append(model.booster_.predict(outer) + latest[2])
        held, raw = np.sort(held, axis=0), np.sort(raw, axis=0)
        calibrator = ConformalIntervalCalibrator(coverage_level=0.8).fit(
            calibration.target, held[0], held[2]
        )
        lower, upper = calibrator.transform(raw[0], raw[2])
        np.savez(stem.with_suffix(".npz"), target=evaluate.target, raw=raw, lower=lower,
                 upper=upper, issue=evaluate.issue.as_unit("ns").asi8)  # fmt: skip
        # Alerts compare each new reading with its ten-minute-ahead interval.
        alerts = (
            find_alerts(evaluate.target_time, evaluate.target, lower, upper)
            if horizon == "10m"
            else None
        )
        json_dump(
            {
                "alerts": alerts,
                "building": building, "horizon": horizon, "features": name, "split": split,
                "rows": len(evaluate), "calibration_rows": len(calibration),
                "adjustment_wh": calibrator.adjustment_,
                "raw": evaluate_probabilistic(evaluate.target, *raw),
                "calibrated": evaluate_probabilistic(evaluate.target, lower, raw[1], upper),
                "p50": evaluate_point(evaluate.target, raw[1]),
                "seconds": time.perf_counter() - started,
            },
            stem.with_suffix(".json"),
        )  # fmt: skip
        done.append(stem.name)
    return done


def corrupt_history(part: Partition, columns: tuple[str, ...], *, seed: int,
                    missing_percent: float = 0, outage_hours: int = 0,
                    noise: float = 0) -> Partition:  # fmt: skip
    """Damage the underlying readings once, then rebuild every window from them.

    A lost reading is replaced by the last one received before it. Targets, training
    rows and energy history are untouched.
    """
    rng = np.random.default_rng(seed)
    times = part.issue.as_unit("ns").asi8[:, None] - np.arange(LOOKBACK) * STEP_NS
    timeline, first, inverse = np.unique(times, return_index=True, return_inverse=True)
    inverse = inverse.reshape(times.shape)
    lost = rng.random(len(timeline)) < missing_percent / 100
    if outage_hours:
        length = outage_hours * 3600 * 10**9
        # The outage starts inside the scored period and is always seen by the model.
        issues = part.issue.as_unit("ns").asi8
        latest_start = max(issues[0], issues[-1] - length)
        begin = rng.choice(issues[issues <= latest_start])
        lost |= (timeline >= begin) & (timeline < begin + length)
    lost[0] = False
    held = np.maximum.accumulate(np.where(lost, 0, np.arange(len(timeline))))
    history = dict(part.history)
    for column in columns:
        series = part.history[column].reshape(-1)[first][held]
        if noise:
            series = np.maximum(0, series + rng.normal(0, noise, len(series)))
        history[column] = series[inverse].astype(np.float32)
    future = dict(part.future)
    if "occupancy" in columns:
        future |= occupancy_forecasts(history["occupancy"], future["E1"].shape[1])
    return Partition(part.building, history, future, part.target, part.issue, part.target_time)


def robustness_cases() -> dict[str, dict]:
    groups = {
        "weather": WEATHER,
        "occupancy": ("occupancy",),
        "combined": ("occupancy", *WEATHER),
    }
    cases = {}
    for group, columns in groups.items():
        for percent in MISSING_PERCENT:
            cases[f"{group}/missing-{percent}"] = {"columns": columns, "missing_percent": percent}
        for hours in OUTAGE_HOURS:
            cases[f"{group}/outage-{hours}h"] = {"columns": columns, "outage_hours": hours}
    cases["occupancy/noise-5"] = {"columns": ("occupancy",), "noise": OCCUPANCY_NOISE}
    return cases


def run_robustness(root: str, building: str, horizon: str, model: str, name: str,
                   split: str, threads: int) -> list:  # fmt: skip
    """Train on clean data and score damaged inputs, averaged over three draws."""
    root = Path(root)
    stem = result_stem(root, f"robustness-{split}", f"{building}/{horizon}/{model}/{name}")
    if stem.with_suffix(".json").exists():
        return []
    train = load_partition(root, building, horizon, "train")
    evaluate = load_partition(root, building, horizon, split)
    fitting, stopping = split_for_stopping(train) if model == "decode_lstm" else (train, None)
    cases = robustness_cases()
    changes: dict[str, list] = {case: [] for case in cases}
    affected: dict[str, list] = {case: [] for case in cases}
    clean_mae = None
    started = time.perf_counter()
    for draw in SEEDS:
        variants = [evaluate]
        for case, options in cases.items():
            draw_seed = int(stable_hash([building, horizon, case, draw]), 16) % 2**32
            variants.append(corrupt_history(evaluate, seed=draw_seed, **options))
        # One fit scores the clean and damaged inputs together.
        prediction = fit_predict(
            model, fitting, concatenate(variants), name,
            seed=SEEDS[0], threads=threads, stopping=stopping,
        ).reshape(len(variants), len(evaluate))  # fmt: skip
        errors = np.abs(prediction - evaluate.target).mean(axis=1)
        clean_mae = float(errors[0])
        clean_features = evaluate.features(name)
        for case, variant, error in zip(cases, variants[1:], errors[1:], strict=True):
            changes[case].append(100 * (error / clean_mae - 1))
            touched = (variant.features(name) != clean_features).any(axis=1).mean()
            affected[case].append(100 * float(touched))
    json_dump(
        {
            "building": building, "horizon": horizon, "model": model, "features": name,
            "split": split, "rows": len(evaluate), "clean_mae": clean_mae,
            "mae_change_percent": {k: float(np.mean(v)) for k, v in changes.items()},
            "draws": changes,
            "rows_affected_percent": {k: float(np.mean(v)) for k, v in affected.items()},
            "seconds": time.perf_counter() - started,
        },
        stem.with_suffix(".json"),
    )  # fmt: skip
    return [stem.name]


def run_importance(root: str, building: str, horizon: str, model: str, name: str,
                   split: str, threads: int) -> list:  # fmt: skip
    """How much error rises when one whole input group is shuffled between rows.

    This describes what the fitted model relies on. It is not a causal effect.
    """
    root = Path(root)
    stem = result_stem(root, f"importance-{split}", f"{building}/{horizon}/{model}/{name}")
    if stem.with_suffix(".json").exists():
        return []
    train = load_partition(root, building, horizon, "train")
    evaluate = load_partition(root, building, horizon, split)
    fitting, stopping = split_for_stopping(train) if model == "decode_lstm" else (train, None)
    groups = {
        "energy": (("energy",), ()),
        "calendar": (CALENDAR, CALENDAR),
        "weather": (WEATHER, ()),
        "occupancy": (("occupancy",), ("E1", "E2", "F")),
    }
    variants, labels = [evaluate], []
    for group, (past, ahead) in groups.items():
        for draw in SEEDS:
            order = np.random.default_rng(draw).permutation(len(evaluate))
            history = {k: v[order] if k in past else v for k, v in evaluate.history.items()}
            future = {k: v[order] if k in ahead else v for k, v in evaluate.future.items()}
            variants.append(
                Partition(building, history, future, evaluate.target, evaluate.issue,
                          evaluate.target_time)
            )  # fmt: skip
            labels.append(group)
    prediction = fit_predict(
        model, fitting, concatenate(variants), name,
        seed=SEEDS[0], threads=threads, stopping=stopping,
    ).reshape(len(variants), len(evaluate))  # fmt: skip
    errors = np.abs(prediction - evaluate.target).mean(axis=1)
    increase = pd.Series(errors[1:] - errors[0]).groupby(labels).mean()
    json_dump(
        {
            "building": building, "horizon": horizon, "model": model, "features": name,
            "split": split, "clean_mae": float(errors[0]),
            "mae_increase_wh": {k: float(v) for k, v in increase.items()},
            "mae_increase_percent": {
                k: float(100 * v / errors[0]) for k, v in increase.items()
            },
        },
        stem.with_suffix(".json"),
    )  # fmt: skip
    return [stem.name]
