from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest


def pytest_configure(config: pytest.Config) -> None:
    # API modules initialize storage during collection, before fixtures run.
    output = TemporaryDirectory(prefix="campus-pytest-", ignore_cleanup_errors=True)
    env = pytest.MonkeyPatch()
    root = Path(output.name)
    env.setenv("CAMPUS_DATABASE_URL", "sqlite:///" + (root / "test.db").as_posix())
    env.setenv("CAMPUS_ARTIFACT_ROOT", str(root / "artifacts"))
    env.setenv("CAMPUS_DATA_ROOT", str(root / "data"))
    config.add_cleanup(output.cleanup)
    config.add_cleanup(env.undo)


@pytest.fixture
def regular_frame() -> pd.DataFrame:
    timestamps = pd.date_range("2024-01-01", periods=500, freq="10min", tz="UTC")
    rows = []
    for building in ("A", "B"):
        for index, timestamp in enumerate(timestamps):
            occupancy = float((index % 50) + (10 if building == "B" else 0))
            rows.append(
                {
                    "timestamp": timestamp,
                    "building_id": building,
                    "energy_wh": 100 + 2 * occupancy + np.sin(index / 10),
                    "occupancy": occupancy,
                    "temperature_c": 25 + np.sin(index / 30),
                    "humidity_pct": 55,
                    "working_day": float(timestamp.dayofweek < 5),
                    "high_activity": float(timestamp.dayofweek < 5),
                }
            )
    return pd.DataFrame(rows)
