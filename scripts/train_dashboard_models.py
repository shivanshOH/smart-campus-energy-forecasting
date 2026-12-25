"""Train the models behind the dashboard's Explainability and Scenario pages.

These are demonstration models on August-September 2016. They are separate from the
final study and never use its 2017 test period.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

from campus_forecast.schema import FeatureConfiguration
from campus_forecast.services import run_training_experiment
from campus_forecast.storage import persist_result
from campus_forecast.study import BUILDINGS, ENERGY_CONFIG

PERIOD = ("2016-08-01T00:00:00+05:30", "2016-09-30T23:50:00+05:30")


def train(building: str, horizon: str) -> dict:
    return run_training_experiment(
        root="data/raw/i_blend",
        dataset_id="i_blend",
        dataset_version="4b9a1a29f0c21ef6",
        building_id=building,
        model_name="lightgbm",
        horizon_name=horizon,
        lookback_hours=3,
        feature_configuration=FeatureConfiguration.PREDICTED_OCCUPANCY,
        random_seed=17,
        energy_config=ENERGY_CONFIG,
        occupancy_model_name="seasonal_naive",
        analysis_period=PERIOD,
    )


def main() -> None:
    cells = list(product(BUILDINGS, ("10m", "1h")))
    with ProcessPoolExecutor(max_workers=3) as pool:
        for (building, horizon), result in zip(cells, pool.map(train, *zip(*cells)), strict=True):
            persist_result(result)
            print(building, horizon, result["experiment_id"], flush=True)


if __name__ == "__main__":
    main()
