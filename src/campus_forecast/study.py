"""Two-stage occupancy study: choose on validation data, then test once.

Stage order: ``prepare`` -> ``select`` -> ``freeze`` -> ``rehearse`` -> ``check`` ->
``test``. Only ``test`` ever constructs test rows. It refuses to run until the selection is
frozen and every analysis has been rehearsed on validation data. Every feature set is scored on identical issue times,
so a difference between two sets can only come from their features or the model.

Each horizon is scored at its end point (10 minutes, 1, 6 and 24 hours ahead).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from campus_forecast.data.clock import CLOCK_PROTOCOL
from campus_forecast.data.loader import discover_files
from campus_forecast.data.provenance import source_provenance
from campus_forecast.evaluation.metrics import evaluate_point
from campus_forecast.evaluation.statistics import paired_block_comparison
from campus_forecast.exceptions import DataUnavailableError, DataValidationError
from campus_forecast.schema import (
    EnergyMeasurementConfig,
    FeatureConfiguration,
    IrregularIntervalPolicy,
    MeasurementSemantics,
    MeasurementUnit,
)
from campus_forecast.utils import json_dump, stable_hash

BUILDINGS = ("acb", "bh", "db", "gh", "lb", "lcb", "srb")
HORIZON_STEPS = {"10m": 1, "1h": 6, "6h": 36, "24h": 144}
PERIOD = ("2017-07-25T00:00:00+05:30", "2017-10-22T23:50:00+05:30")
SEEDS = (17, 42, 73)
ADAPTATION_DAYS = (1, 3, 7, 14, 30)
LOOKBACK = 144

CALENDAR = (
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "month_sin", "month_cos", "working_day", "high_activity",
)  # fmt: skip
WEATHER = ("temperature_c", "humidity_pct")
# History columns, future calendar, and the source of future occupancy (if any).
FEATURE_SETS = {
    "A": (("energy",), False, None),
    "B": (("energy", *CALENDAR), True, None),
    "C": (("energy", *WEATHER, *CALENDAR), True, None),
    "D": (("energy", "occupancy", *WEATHER, *CALENDAR), True, None),
    "E1": (("energy", *WEATHER, *CALENDAR), True, "E1"),
    "E2": (("energy", *WEATHER, *CALENDAR), True, "E2"),
    "F": (("energy", *WEATHER, *CALENDAR), True, "F"),
}
# Added after validation, before testing: occupancy without weather, compared with B.
WEATHER_FREE_SETS = {
    "B+E1": (("energy", *CALENDAR), True, "E1"),
    "B+E2": (("energy", *CALENDAR), True, "E2"),
}
NAIVE_MODELS = ("persistence", "seasonal_naive")
FAST_MODELS = ("ridge", "lightgbm", "lightgbm_change")
SEEDED_MODELS = ("random_forest", "decode_lstm")
LEARNED_MODELS = (*FAST_MODELS, *SEEDED_MODELS)

ENERGY_CONFIG = EnergyMeasurementConfig(
    source_unit=MeasurementUnit.W,
    semantics=MeasurementSemantics.INSTANTANEOUS_POWER,
    source_column="power",
    expected_interval_minutes=1,
    irregular_interval_policy=IrregularIntervalPolicy.USE_ACTUAL_INTERVAL,
    minimum_coverage=1,
)


@dataclass
class Partition:
    """Matched rows of one building, horizon and split."""

    building: str
    history: dict[str, np.ndarray]  # column -> [rows, lags]; lag 0 is the issue time
    future: dict[str, np.ndarray]  # calendar or occupancy source -> [rows, steps]
    target: np.ndarray  # energy at the end of the horizon
    issue: pd.DatetimeIndex
    target_time: pd.DatetimeIndex

    def __len__(self) -> int:
        return len(self.target)

    def take(self, mask) -> Partition:
        return Partition(
            self.building,
            {k: v[mask] for k, v in self.history.items()},
            {k: v[mask] for k, v in self.future.items()},
            self.target[mask],
            self.issue[mask],
            self.target_time[mask],
        )

    def features(self, name: str) -> np.ndarray:
        columns, calendar, occupancy = (FEATURE_SETS | WEATHER_FREE_SETS)[name]
        blocks = [self.history[column] for column in columns]
        if calendar:
            blocks += [self.future[column] for column in CALENDAR]
        if occupancy:
            blocks.append(self.future[occupancy])
        return np.concatenate(blocks, axis=1)


def occupancy_forecasts(history: np.ndarray, horizon: int) -> dict[str, np.ndarray]:
    """E1 repeats the same clock time yesterday; E2 repeats the latest value.

    ``history`` has lag 0 (the issue time) first, so both use the past only.
    """
    steps = np.arange(1, horizon + 1)
    return {"E1": history[:, 144 - steps], "E2": np.repeat(history[:, :1], horizon, axis=1)}


def build_partitions(building: str, horizon: str, root, splits, sources=None):
    """Create the common cohort in which every feature set is available."""
    from campus_forecast.services import _partition_masks, _prepare_issue_table

    steps = HORIZON_STEPS[horizon]
    options = {
        "root": root,
        "building_id": building,
        "horizon_name": horizon,
        "lookback_hours": LOOKBACK // 6,
        "energy_config": ENERGY_CONFIG,
        "analysis_period": PERIOD,
        "sources": sources,
    }
    # D holds every history column; F adds genuinely observed future occupancy.
    past, _, boundaries, _, _ = _prepare_issue_table(
        feature_configuration=FeatureConfiguration.HISTORICAL_OCCUPANCY, **options
    )
    oracle, *_ = _prepare_issue_table(
        feature_configuration=FeatureConfiguration.ORACLE_OCCUPANCY, **options
    )
    masks = dict(
        zip(("train", "validation", "test"), _partition_masks(past, boundaries), strict=True)
    )
    oracle_position = pd.Series(np.arange(len(oracle.features)), index=oracle.issue_timestamps)
    shared = past.issue_timestamps.isin(oracle_position.index).to_numpy()
    partitions = {}
    for split in splits:
        keep = np.asarray(masks[split]) & shared
        if not keep.any():
            raise DataUnavailableError(f"{building}/{horizon} has no matched {split} rows")
        rows = past.features.loc[keep]
        other = oracle.features.iloc[oracle_position.loc[past.issue_timestamps[keep]].to_numpy()]

        def lags(column, rows=rows):
            return rows[[f"{column}_lag_{lag}" for lag in range(LOOKBACK)]].to_numpy(np.float32)

        def ahead(column, frame):
            return frame[[f"future_{column}_h{s}" for s in range(1, steps + 1)]].to_numpy(
                np.float32
            )

        history = {"energy": lags("energy_wh")}
        history |= {column: lags(column) for column in ("occupancy", *WEATHER, *CALENDAR)}
        future = {column: ahead(column, rows) for column in CALENDAR}
        future |= occupancy_forecasts(history["occupancy"], steps)
        future["F"] = ahead("occupancy", other)
        partitions[split] = Partition(
            building,
            history,
            future,
            past.targets.loc[keep].iloc[:, -1].to_numpy(dtype=float),
            pd.DatetimeIndex(past.issue_timestamps[keep]),
            pd.DatetimeIndex(past.target_timestamps.loc[keep].iloc[:, -1]),
        )
    return partitions


def table_path(root: Path, building: str, horizon: str, split: str) -> Path:
    return root / "tables" / f"{building}-{horizon}-{split}.npz"


def save_partition(path: Path, part: Partition) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(
            handle,
            target=part.target,
            issue=part.issue.as_unit("ns").asi8,
            target_time=part.target_time.as_unit("ns").asi8,
            **{f"history__{k}": v for k, v in part.history.items()},
            **{f"future__{k}": v for k, v in part.future.items()},
        )
    temporary.replace(path)


def load_partition(root: Path, building: str, horizon: str, split: str) -> Partition:
    with np.load(table_path(root, building, horizon, split)) as data:
        groups: dict[str, dict] = {"history": {}, "future": {}}
        for key in data.files:
            if "__" in key:
                kind, name = key.split("__")
                groups[kind][name] = data[key]
        return Partition(
            building,
            groups["history"],
            groups["future"],
            data["target"],
            pd.DatetimeIndex(pd.to_datetime(data["issue"], utc=True)),
            pd.DatetimeIndex(pd.to_datetime(data["target_time"], utc=True)),
        )


def prepare_building(building: str, data_root: str, root: str, splits: tuple[str, ...]) -> dict:
    from campus_forecast.services import load_dataset_directory

    root = Path(root)
    pending = [
        h
        for h in HORIZON_STEPS
        if not all(table_path(root, building, h, s).exists() for s in splits)
    ]
    sources = None
    if pending:
        sources = load_dataset_directory(
            data_root, energy_config=ENERGY_CONFIG, building_id=building
        )
    for horizon in pending:
        for split, part in build_partitions(
            building, horizon, data_root, splits, sources=sources
        ).items():
            save_partition(table_path(root, building, horizon, split), part)
    counts = {}
    for horizon, split in product(HORIZON_STEPS, splits):
        part = load_partition(root, building, horizon, split)
        counts[f"{horizon}/{split}"] = {
            "rows": len(part),
            "target_days": int(part.target_time.tz_convert("Asia/Kolkata").normalize().nunique()),
        }
    return {"building": building, "counts": counts}


def fit_predict(model: str, train: Partition, evaluate: Partition, name: str, *, seed: int,
                threads: int, stopping: Partition | None = None) -> np.ndarray:  # fmt: skip
    """Fit on training rows only and predict energy in Wh."""
    energy = evaluate.history["energy"].astype(float)
    if model == "persistence":
        return energy[:, 0]
    if model == "seasonal_naive":
        steps = round((evaluate.target_time[0] - evaluate.issue[0]) / pd.Timedelta("10min"))
        return energy[:, (144 - steps) % 144]
    x, z = train.features(name), evaluate.features(name)
    if model == "ridge":
        return _ridge(x, train.target, z)
    if model in {"lightgbm", "lightgbm_change"}:
        from lightgbm import LGBMRegressor

        # The change form predicts the difference from the latest reading.
        change = model == "lightgbm_change"
        base = train.history["energy"][:, 0].astype(float) if change else 0.0
        estimator = LGBMRegressor(
            n_estimators=100, learning_rate=0.05, num_leaves=31, random_state=seed,
            verbosity=-1, n_jobs=threads, deterministic=True, force_col_wise=True,
        ).fit(x, train.target - base)  # fmt: skip
        return estimator.booster_.predict(z) + (energy[:, 0] if change else 0.0)
    if model == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        estimator = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=threads)
        return estimator.fit(x, train.target).predict(z)
    if model == "decode_lstm":
        return _lstm(train, evaluate, stopping, name, seed, threads)
    raise DataValidationError(f"Unknown study model: {model}")


def _ridge(x, y, z) -> np.ndarray:
    """Penalty chosen on the last fifth of the training period, then refitted."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def fitted(alpha, a, b):
        return make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(a, b)

    x, z = x.astype(float), z.astype(float)
    cut = int(len(x) * 0.8)
    errors = {
        alpha: np.abs(fitted(alpha, x[:cut], y[:cut]).predict(x[cut:]) - y[cut:]).mean()
        for alpha in (1.0, 100.0, 10_000.0)
    }
    return fitted(min(errors, key=errors.get), x, y).predict(z)


def _lstm(train, evaluate, stopping, name, seed, threads) -> np.ndarray:
    import torch

    from campus_forecast.models.energy import DecodeLSTMRegressor

    if stopping is None:
        raise DataValidationError("The LSTM needs separate rows for early stopping")
    torch.set_num_threads(threads)
    columns, calendar, occupancy = (FEATURE_SETS | WEATHER_FREE_SETS)[name]
    future = [*(CALENDAR if calendar else ()), *([occupancy] if occupancy else [])]

    def sequence(part):
        # Oldest reading first; end-of-horizon values repeat along the sequence.
        past = np.stack([part.history[c][:, ::-1] for c in columns], axis=2)
        if not future:
            return past
        ends = np.stack([part.future[c][:, -1] for c in future], axis=1)
        return np.concatenate([past, np.repeat(ends[:, None, :], LOOKBACK, axis=1)], axis=2)

    x = sequence(train)
    low, high = x.min(axis=(0, 1)), x.max(axis=(0, 1))
    width = np.where(high > low, high - low, 1)
    y_low, y_width = train.target.min(), max(np.ptp(train.target), 1e-9)

    def scaled(part):
        return ((sequence(part) - low) / width).astype(np.float32)

    model = DecodeLSTMRegressor(seed=seed)
    model.fit(
        scaled(train),
        ((train.target - y_low) / y_width)[:, None],
        validation=(scaled(stopping), ((stopping.target - y_low) / y_width)[:, None]),
    )
    return np.asarray(model.predict(scaled(evaluate))).reshape(-1) * y_width + y_low


def split_for_stopping(train: Partition) -> tuple[Partition, Partition]:
    """Last fifth of training rows, purged so no target crosses the boundary."""
    boundary = train.issue[int(len(train) * 0.8)]
    return train.take(train.target_time <= boundary), train.take(train.issue >= boundary)


def result_stem(root: Path, stage: str, key: str) -> Path:
    return root / stage / key.replace("/", "-")


def save_scores(stem: Path, row: dict, part: Partition, prediction: np.ndarray) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    if not np.isfinite(prediction).all():
        raise DataValidationError(f"Non-finite predictions: {stem.name}")
    np.savez(stem.with_suffix(".npz"), prediction=prediction, target=part.target,
             issue=part.issue.as_unit("ns").asi8)  # fmt: skip
    # The JSON is written last, so its presence marks a complete result.
    json_dump({**row, "rows": len(part), **evaluate_point(part.target, prediction)},
              stem.with_suffix(".json"))  # fmt: skip


def run_group(root: str, building: str, horizon: str, models: tuple[str, ...],
              sets: tuple[str, ...], seeds: tuple[int, ...], split: str, threads: int) -> list:  # fmt: skip
    """Score one building and horizon, skipping results that already exist."""
    root = Path(root)
    train = load_partition(root, building, horizon, "train")
    evaluate = load_partition(root, building, horizon, split)
    done = []
    for model, name, seed in product(models, sets, seeds):
        if model in NAIVE_MODELS and name != sets[0]:
            continue
        if model not in SEEDED_MODELS and seed != seeds[0]:
            continue
        label = "none" if model in NAIVE_MODELS else name
        key = f"{building}/{horizon}/{model}/{label}/{seed}"
        stem = result_stem(root, split, key)
        if stem.with_suffix(".json").exists():
            continue
        started = time.perf_counter()
        fitting, stopping = split_for_stopping(train) if model == "decode_lstm" else (train, None)
        prediction = fit_predict(
            model, fitting, evaluate, name, seed=seed, threads=threads, stopping=stopping
        )
        row = {
            "building": building, "horizon": horizon, "model": model, "features": label,
            "seed": seed, "split": split, "seconds": time.perf_counter() - started,
        }  # fmt: skip
        save_scores(stem, row, evaluate, prediction)
        done.append(key)
    return done


def _relative(part: Partition, name: str, change: bool) -> dict[str, np.ndarray]:
    """Express energy relative to each row's own previous-day mean.

    Buildings differ greatly in size; this uses only readings available at issue.
    ``weight`` turns the squared relative error back into squared Wh error for a
    building of average size one, so near-zero days cannot dominate a pooled fit.
    """
    energy = part.history["energy"].astype(float)
    scale = np.maximum(energy.mean(axis=1), 1.0)
    base = energy[:, 0] if change else np.zeros(len(part))
    scaled = Partition(
        part.building,
        {**part.history, "energy": (energy / scale[:, None]).astype(np.float32)},
        part.future, part.target, part.issue, part.target_time,
    )  # fmt: skip
    return {
        "x": scaled.features(name),
        "y": (part.target - base) / scale,
        "weight": (scale / scale.mean()) ** 2,
        "scale": scale,
        "base": base,
    }


def run_transfer_group(root: str, building: str, horizon: str, sets: tuple[str, ...],
                       split: str, threads: int, model: str = "lightgbm_change") -> list:  # fmt: skip
    """Hold out one building; adapt with its last k labelled training days."""
    from lightgbm import LGBMRegressor

    root = Path(root)
    done = []
    own = load_partition(root, building, horizon, "train")
    evaluate = load_partition(root, building, horizon, split)
    cutoff = own.target_time.max()
    names = [
        (name, days)
        for name, days in product(sets, (0, *ADAPTATION_DAYS))
        if not result_stem(root, f"transfer-{split}", f"{building}/{horizon}/{name}/{days}")
        .with_suffix(".json")
        .exists()
    ]
    if not names:
        return done
    others = []
    for other in BUILDINGS:
        if other != building:
            part = load_partition(root, other, horizon, "train")
            others.append(part.take(part.target_time <= cutoff))

    change = model == "lightgbm_change"

    def fit(*rows):
        x, y, weight = (np.concatenate([r[k] for r in rows]) for k in ("x", "y", "weight"))
        return LGBMRegressor(
            n_estimators=100, learning_rate=0.05, num_leaves=31, random_state=SEEDS[0],
            verbosity=-1, n_jobs=threads, deterministic=True, force_col_wise=True,
        ).fit(x, y, sample_weight=weight)  # fmt: skip

    for name in sets:
        wanted = [days for n, days in names if n == name]
        if not wanted:
            continue
        source = [_relative(part, name, change) for part in others]
        unseen = _relative(evaluate, name, change)
        for days in wanted:
            # Labels fall inside the k-day budget; earlier readings are input context.
            local = own.take(own.target_time > cutoff - pd.Timedelta(days=days))
            variants = {}
            started = time.perf_counter()
            if days == 0:
                variants["zero_shot"] = fit(*source)
            elif len(local) >= 40:
                labelled = _relative(local, name, change)
                variants["few_shot"] = fit(*source, labelled)
                variants["local_only"] = fit(labelled)
            predictions = {
                k: m.booster_.predict(unseen["x"]) * unseen["scale"] + unseen["base"]
                for k, m in variants.items()
            }
            stem = result_stem(root, f"transfer-{split}", f"{building}/{horizon}/{name}/{days}")
            stem.parent.mkdir(parents=True, exist_ok=True)
            np.savez(stem.with_suffix(".npz"), target=evaluate.target,
                     issue=evaluate.issue.as_unit("ns").asi8, **predictions)  # fmt: skip
            json_dump(
                {
                    "building": building, "horizon": horizon, "features": name, "days": days,
                    "split": split, "adaptation_rows": 0 if days == 0 else len(local),
                    "rows": len(evaluate), "seconds": time.perf_counter() - started,
                    "status": "scored" if variants else "too_few_adaptation_rows",
                    "scores": {
                        k: evaluate_point(evaluate.target, p) for k, p in predictions.items()
                    },
                },
                stem.with_suffix(".json"),
            )  # fmt: skip
            done.append(stem.name)
    return done


def collect(folder: Path) -> pd.DataFrame:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]
    if not rows:
        raise DataUnavailableError(f"No results in {folder}")
    return pd.DataFrame(rows)


def sign_flip_p(differences) -> float:
    """Exact two-sided test treating buildings, not ten-minute rows, as the sample."""
    d = np.asarray(differences, dtype=float)
    signs = np.array(list(product((1, -1), repeat=len(d))))
    return float((np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12).mean())


def holm(p_values) -> list[float]:
    """Holm-adjusted p-values, in the original order."""
    order = np.argsort(p_values)
    adjusted, running = np.empty(len(order)), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted.tolist()


def compare_sets(root: Path, stage: str, horizon: str, model: str, baseline: str,
                 candidate: str, seeds=(SEEDS[0],)) -> pd.DataFrame:  # fmt: skip
    """Paired MAE change of candidate against baseline; negative favours candidate."""
    rows = []
    for building in BUILDINGS:
        predictions, target, issue = {}, None, None
        for name in (baseline, candidate):
            draws = []
            for seed in seeds:
                key = f"{building}/{horizon}/{model}/{name}/{seed}"
                with np.load(result_stem(root, stage, key).with_suffix(".npz")) as data:
                    draws.append(data["prediction"])
                    if target is None:
                        target, issue = data["target"], data["issue"]
                    elif not np.array_equal(issue, data["issue"]):
                        raise DataValidationError("Compared results use different rows")
            predictions[name] = np.mean(draws, axis=0)
        base_mae = np.abs(target - predictions[baseline]).mean()
        paired = paired_block_comparison(
            target, predictions[baseline], predictions[candidate],
            pd.to_datetime(issue, utc=True), seed=SEEDS[1],
        )  # fmt: skip
        rows.append(
            {
                "horizon": horizon, "building": building, "model": model,
                "baseline": baseline, "candidate": candidate, "baseline_mae": base_mae,
                "change_percent": 100
                * (np.abs(target - predictions[candidate]).mean() / base_mae - 1),
                "paired": paired,
            }
        )  # fmt: skip
    return pd.DataFrame(rows)


def relative_scores(scores: pd.DataFrame) -> pd.DataFrame:
    """Divide each MAE by that building's better naive baseline."""
    naive = scores[scores.model.isin(NAIVE_MODELS)]
    best = naive.groupby(["building", "horizon"]).mae.min().rename("naive_mae")
    learned = scores[~scores.model.isin(NAIVE_MODELS)].join(best, on=["building", "horizon"])
    return learned.assign(mae_ratio=learned.mae / learned.naive_mae)


def choose(scores: pd.DataFrame) -> dict:
    """Apply the selection rules in docs/STUDY_PROTOCOL.md to validation scores."""
    if set(scores.split) != {"validation"}:
        raise DataValidationError("Selection may use validation scores only")
    ratios = relative_scores(scores)
    ratios = ratios[ratios.seed == SEEDS[0]]
    expected = set(product(BUILDINGS, HORIZON_STEPS, LEARNED_MODELS, ("C",))) | set(
        product(BUILDINGS, HORIZON_STEPS, FAST_MODELS, ("E1", "E2"))
    )
    present = set(
        ratios[["building", "horizon", "model", "features"]].itertuples(index=False, name=None)
    )
    if expected - present:
        raise DataUnavailableError(f"{len(expected - present)} validation results are missing")
    average = ratios.groupby(["horizon", "model", "features"]).mae_ratio.mean()
    chosen = {}
    for horizon in HORIZON_STEPS:
        candidates = {m: float(average[horizon, m, "C"]) for m in LEARNED_MODELS}
        model = min(candidates, key=candidates.get)
        estimators = {e: float(average[horizon, model, e]) for e in ("E2", "E1")}
        chosen[horizon] = {
            "model": model,
            "estimator": min(estimators, key=estimators.get),
            "model_ratios_on_C": candidates,
            "estimator_ratios": estimators,
        }
    return chosen


def summarize_stage(root: Path, stage: str) -> dict:
    scores = collect(root / stage)
    ratios = relative_scores(scores)
    summary = {
        "stage": stage,
        "mean_mae_ratio_to_best_naive": {
            f"{h}/{m}/{f}": float(v)
            for (h, m, f), v in ratios.groupby(["horizon", "model", "features"])
            .mae_ratio.mean()
            .items()
        },
        "comparisons": [],
    }
    for (horizon, model), group in ratios.groupby(["horizon", "model"]):
        seeds = tuple(sorted(int(seed) for seed in group.seed.unique()))
        available = group.groupby("features").size()
        complete = set(available[available == len(BUILDINGS) * len(seeds)].index)
        pairs = [("C", name) for name in sorted(complete - {"C", *WEATHER_FREE_SETS})]
        pairs += [("B", name) for name in sorted(complete & set(WEATHER_FREE_SETS))]
        for baseline, candidate in pairs:
            if baseline not in complete:
                continue
            table = compare_sets(root, stage, horizon, model, baseline, candidate, seeds)
            change = table.change_percent
            summary["comparisons"].append(
                {
                    "horizon": horizon, "model": model, "baseline": baseline,
                    "candidate": candidate, "mean_change_percent": float(change.mean()),
                    "buildings_improved": int((change < 0).sum()),
                    "buildings": len(table), "sign_flip_p": sign_flip_p(change),
                    "per_building": table[
                        ["building", "baseline_mae", "change_percent", "paired"]
                    ].to_dict("records"),
                }
            )  # fmt: skip
    return summary


def write_summary(root: Path, stage: str, destination: Path) -> dict:
    destination.mkdir(parents=True, exist_ok=True)
    scores = collect(root / stage)
    scores.sort_values(["horizon", "building", "model", "features", "seed"]).to_csv(
        destination / f"{stage}-scores.csv", index=False
    )
    summary = summarize_stage(root, stage)
    if (root / "selection.json").exists():
        chosen = read_selection(root)["per_horizon"]
        primary = [
            row
            for horizon in HORIZON_STEPS
            for row in summary["comparisons"]
            if (row["horizon"], row["model"], row["candidate"])
            == (horizon, chosen[horizon]["model"], chosen[horizon]["estimator"])
        ]
        for row, adjusted in zip(primary, holm([r["sign_flip_p"] for r in primary]), strict=True):
            row["holm_p"] = adjusted
        summary["primary"] = primary
    for study in ("quantiles", "robustness", "importance"):
        if (root / f"{study}-{stage}").exists():
            summary[study] = collect(root / f"{study}-{stage}").to_dict("records")
    json_dump(summary, destination / f"{stage}-summary.json")
    transfer = root / f"transfer-{stage}"
    if transfer.exists():
        rows = [
            {**{k: r[k] for k in ("building", "horizon", "features", "days", "adaptation_rows")},
             "setting": setting, **metrics}
            for r in collect(transfer).to_dict("records")
            for setting, metrics in r["scores"].items()
        ]  # fmt: skip
        pd.DataFrame(rows).to_csv(destination / f"transfer-{stage}-scores.csv", index=False)
    return summary


def freeze(root: Path, destination: Path) -> dict:
    path = root / "selection.json"
    if path.exists():
        raise DataValidationError("The selection is already frozen; it cannot be changed")
    chosen = choose(collect(root / "validation"))
    selection = {
        "status": "frozen",
        "frozen_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "rules": "docs/STUDY_PROTOCOL.md",
        "per_horizon": chosen,
    }
    json_dump(selection, path)
    json_dump(selection, destination / "selection.json")
    return selection


def study_identity(data_root: str) -> dict:
    provenance = source_provenance(data_root, discover_files(data_root))
    if not provenance["verified_official_i_blend"]:
        raise DataUnavailableError("The study requires the verified official I-BLEND sources")
    design = {
        "fingerprint": provenance["fingerprint"],
        "period": PERIOD,
        "measurement": ENERGY_CONFIG.to_dict(),
        "lookback_steps": LOOKBACK,
        "horizons": HORIZON_STEPS,
        "feature_sets": {k: list(map(str, v)) for k, v in FEATURE_SETS.items()},
        "protocol": "matched-endpoint-v1",
        "clock": CLOCK_PROTOCOL,
    }
    return {**design, "study_id": stable_hash(design)}


def read_selection(root: Path) -> dict:
    path = root / "selection.json"
    if not path.exists():
        raise DataValidationError("Test data stay locked until the selection is frozen")
    selection = json.loads(path.read_text(encoding="utf-8"))
    if selection.get("status") != "frozen":
        raise DataValidationError("Test data stay locked until the selection is frozen")
    return selection


def final_calls(root: str, selection: dict, split: str, threads: int) -> list[tuple]:
    """Every scoring task; identical for the rehearsal and the test period."""
    from campus_forecast import study_extras as extras

    chosen = selection["per_horizon"]
    cells = list(product(HORIZON_STEPS, BUILDINGS))
    seeds = SEEDS if split == "test" else SEEDS[:1]
    return [
        ("Forecasts", run_group, [
            (root, b, h, (*NAIVE_MODELS, chosen[h]["model"]),
             ("A", "B", "C", "D", chosen[h]["estimator"], "F",
              f"B+{chosen[h]['estimator']}"), seeds, split, threads)
            for h, b in cells
        ]),
        ("All models on C", run_group, [
            (root, b, h, LEARNED_MODELS, ("C",), seeds, split, threads) for h, b in cells
        ]),
        ("Unseen buildings", run_transfer_group, [
            (root, b, h, ("C", chosen[h]["estimator"]), split, threads, chosen[h]["model"])
            for h, b in cells
        ]),
        ("Uncertainty", extras.run_quantiles, [
            (root, b, h, ("C", chosen[h]["estimator"]), split, threads) for h, b in cells
        ]),
        ("Robustness", extras.run_robustness, [
            (root, b, h, chosen[h]["model"], chosen[h]["estimator"], split, threads)
            for h, b in cells
        ]),
        ("Explanation", extras.run_importance, [
            (root, b, h, chosen[h]["model"], chosen[h]["estimator"], split, threads)
            for h, b in cells
        ]),
    ]  # fmt: skip


def expected_results(selection: dict, split: str) -> dict[str, set[str]]:
    """File names that must exist for a stage to count as complete."""
    folders: dict[str, set[str]] = {
        name: set()
        for name in (split, f"transfer-{split}", f"quantiles-{split}", f"robustness-{split}",
                     f"importance-{split}")
    }  # fmt: skip
    for horizon, building in product(HORIZON_STEPS, BUILDINGS):
        model = selection["per_horizon"][horizon]["model"]
        estimator = selection["per_horizon"][horizon]["estimator"]
        cell = f"{building}-{horizon}"
        seeds = SEEDS if split == "test" else SEEDS[:1]
        wanted = {(model, f) for f in ("A", "B", "C", "D", estimator, "F", f"B+{estimator}")}
        wanted |= {(m, "C") for m in LEARNED_MODELS}
        for m, f in wanted:
            for seed in seeds if m in SEEDED_MODELS else SEEDS[:1]:
                folders[split].add(f"{cell}-{m}-{f}-{seed}")
        folders[split] |= {f"{cell}-{m}-none-{SEEDS[0]}" for m in NAIVE_MODELS}
        for name in ("C", estimator):
            folders[f"transfer-{split}"] |= {
                f"{cell}-{name}-{days}" for days in (0, *ADAPTATION_DAYS)
            }
            folders[f"quantiles-{split}"].add(f"{cell}-{name}")
        folders[f"robustness-{split}"].add(f"{cell}-{model}-{estimator}")
        folders[f"importance-{split}"].add(f"{cell}-{model}-{estimator}")
    return folders


def implausible_transfer(root: Path, limit: float = 3.0) -> list[str]:
    """Average errors several times a naive rule indicate a broken method, not a finding."""
    scores = collect(root / "validation")
    naive = scores[scores.model.isin(NAIVE_MODELS)].groupby(["building", "horizon"]).mae.min()
    ratios: dict[tuple, list] = {}
    for row in collect(root / "transfer-validation").to_dict("records"):
        for setting, metrics in row["scores"].items():
            key = (row["horizon"], setting, row["days"])
            ratios.setdefault(key, []).append(
                metrics["mae"] / naive[row["building"], row["horizon"]]
            )
    return [
        f"Transfer {'/'.join(map(str, key))} averages {np.mean(values):.1f} times the naive error"
        for key, values in ratios.items()
        if np.mean(values) > limit
    ]


def check_readiness(root: Path) -> dict:
    """Everything that must hold before the test period may be opened."""
    selection = read_selection(root)
    missing = {
        folder: len(names - {p.stem for p in (root / folder).glob("*.json")})
        for folder, names in expected_results(selection, "validation").items()
    }
    problems = [f"{count} results missing in {f}" for f, count in missing.items() if count]
    current = choose(collect(root / "validation"))
    for horizon, frozen in selection["per_horizon"].items():
        if any(current[horizon][k] != frozen[k] for k in ("model", "estimator")):
            problems.append(f"The frozen choice for {horizon} no longer follows from the scores")
    if not problems:
        problems = implausible_transfer(root)
    return {"ready": not problems, "problems": problems}


def require_ready(root: Path) -> dict:
    selection = read_selection(root)
    report = check_readiness(root)
    if not report["ready"]:
        raise DataValidationError(f"Test data stay locked: {'; '.join(report['problems'])}")
    return selection


def run_parallel(function, calls: list[tuple], workers: int) -> None:
    started = time.perf_counter()
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(function, *call): call for call in calls}
        for number, future in enumerate(as_completed(futures), 1):
            call = futures[future]
            label = "/".join(str(v) for v in (call[:1] if function is prepare_building else call[1:3]))
            try:
                outcome = future.result()
                count = len(outcome) if isinstance(outcome, list) else 1
                note = f"{count} new"
            except Exception as exc:
                failures.append(f"{label}: {type(exc).__name__}: {exc}")
                note = f"FAILED {failures[-1]}"
            elapsed = time.perf_counter() - started
            print(f"[{number}/{len(calls)}] {label} {note} ({elapsed:.0f}s)", flush=True)
    if failures:
        raise SystemExit("\n".join(["Some study tasks failed:", *failures]))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=["prepare", "select", "freeze", "rehearse", "check", "test"])
    parser.add_argument("--data-root", default="data/raw/i_blend")
    parser.add_argument("--output", default="artifacts/study")
    parser.add_argument("--evidence", default="docs/evidence/study")
    parser.add_argument("--models", nargs="+", choices=LEARNED_MODELS, default=list(FAST_MODELS))
    parser.add_argument("--features", nargs="+", choices=FEATURE_SETS, default=list(FEATURE_SETS))
    parser.add_argument("--horizons", nargs="+", choices=HORIZON_STEPS, default=list(HORIZON_STEPS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[SEEDS[0]])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) // 4))
    args = parser.parse_args(argv)
    identity = study_identity(args.data_root)
    root = Path(args.output) / identity["study_id"]
    json_dump(identity, root / "design.json")
    print(f"Study {identity['study_id']} -> {root}", flush=True)
    location, horizons = str(root), args.horizons
    evidence = Path(args.evidence)
    if args.stage == "freeze":
        print(json.dumps(freeze(root, evidence)["per_horizon"], indent=2))
        return
    if args.stage == "check":
        print(json.dumps(check_readiness(root), indent=2))
        return
    selection = None
    if args.stage == "test":
        selection = require_ready(root)
        print(f"Selection frozen at {selection['frozen_at']}", flush=True)
    splits = ("test",) if args.stage == "test" else ("train", "validation")
    if args.stage in {"prepare", "test"}:
        run_parallel(
            prepare_building,
            [(b, args.data_root, location, splits) for b in BUILDINGS],
            args.workers,
        )
    if args.stage == "select":
        run_parallel(
            run_group,
            [
                (location, b, h, (*NAIVE_MODELS, *args.models), tuple(args.features),
                 tuple(args.seeds), "validation", args.threads)
                for h, b in product(horizons, BUILDINGS)
            ],
            args.workers,
        )  # fmt: skip
    if args.stage in {"rehearse", "test"}:
        selection = selection or read_selection(root)
        for title, function, calls in final_calls(location, selection, splits[-1], args.threads):
            print(f"== {title}", flush=True)
            run_parallel(function, calls, args.workers)
        write_summary(root, splits[-1], evidence)


if __name__ == "__main__":
    main()
