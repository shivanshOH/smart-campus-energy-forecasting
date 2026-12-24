"""User-authorized NOAA airport observations supplementing the I-BLEND release."""

from __future__ import annotations

import argparse
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from campus_forecast.data.download import _open, file_hashes
from campus_forecast.exceptions import DataUnavailableError, DataValidationError
from campus_forecast.utils import json_dump

STATION_ID = "42181099999"
NOAA_BASE = "https://noaa-global-hourly-pds.s3.amazonaws.com"


def read_noaa_weather(path: str | Path) -> pd.DataFrame:
    """Decode observed temperatures in tenths of Celsius and retain passed QC.

    Relative humidity is derived from observed temperature/dewpoint using the
    Bolton saturation-vapour-pressure approximation. It is a derived variable.
    Missing and suspect measurements remain missing. METAR reports take priority
    over simultaneous synoptic reports after completeness ranking.
    """
    raw = pd.read_csv(path, dtype={"STATION": str}, low_memory=False)
    if not {"STATION", "DATE", "TMP", "DEW", "REPORT_TYPE"}.issubset(raw):
        raise DataValidationError("NOAA file lacks the documented ISD columns")
    if set(raw.STATION) != {STATION_ID}:
        raise DataValidationError("Unexpected NOAA weather station")

    def temperature(column):
        parts = raw[column].astype(str).str.split(",", expand=True)
        values = pd.to_numeric(parts[0], errors="coerce")
        valid = parts[1].isin(["1", "5"]) & values.ne(9999)
        return (values / 10).where(valid)

    air = temperature("TMP")
    dew = temperature("DEW")
    humidity = 100 * np.exp(17.67 * dew / (243.5 + dew) - 17.67 * air / (243.5 + air))
    humidity = humidity.where(air.between(-80, 60) & dew.between(-100, 60) & dew.le(air))
    output = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(raw.DATE, utc=True, errors="coerce"),
            "temperature_c": air.where(air.between(-80, 60)),
            "humidity_pct": humidity,
            "dewpoint_c": dew,
            "station_id": STATION_ID,
            "report_type": raw.REPORT_TYPE,
        }
    )
    output["_complete"] = output[["temperature_c", "humidity_pct"]].notna().sum(axis=1)
    output["_metar"] = raw.REPORT_TYPE.eq("FM-15").astype(int)
    duplicates = int(output.timestamp.duplicated().sum())
    output = (
        output.dropna(subset=["timestamp"])
        .sort_values(
            ["timestamp", "_complete", "_metar"], ascending=[True, False, False], kind="stable"
        )
        .drop_duplicates("timestamp")
        .drop(columns=["_complete", "_metar"])
        .reset_index(drop=True)
    )
    output.attrs.update(
        source_provider="NOAA NCEI Global Hourly ISD",
        station_id=STATION_ID,
        original_columns=list(raw),
        source_rows=len(raw),
        duplicate_reports_resolved=duplicates,
        accepted_quality_codes=["1", "5"],
        timestamp_semantics="UTC observation time; assumed available at observation time",
        humidity_semantics="Derived percent RH from observed TMP/DEW; Bolton coefficients 17.67 and 243.5 C",
    )
    return output


def acquire_noaa_weather(
    *,
    root="data/raw/noaa_global_hourly",
    years=range(2013, 2018),
    manifest_path="data/raw/i_blend/metadata/weather-extension-manifest.json",
):
    """Preserve annual official files and verify size plus single-part S3 ETag."""
    manifest = {
        "provider": "NOAA NCEI Global Hourly ISD",
        "station_id": STATION_ID,
        "station_name": "INDIRA GANDHI INTL",
        "source_type": "user_authorized_weather_extension",
        "station_inventory_url": "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv",
        "files": [],
        "failures": [],
    }
    inventory_path = Path(root) / "metadata" / "isd-history.csv"
    inventory_path.parent.mkdir(parents=True, exist_ok=True)
    with _open(manifest["station_inventory_url"]) as response, inventory_path.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    inventory = pd.read_csv(inventory_path, dtype=str)
    station = inventory.loc[inventory.USAF + inventory.WBAN == STATION_ID]
    if len(station) != 1:
        raise DataValidationError(
            "NOAA station inventory does not identify a unique airport station"
        )
    manifest["station_metadata"] = {
        key: station.iloc[0][key]
        for key in ("USAF", "WBAN", "STATION NAME", "CTRY", "ICAO", "LAT", "LON", "BEGIN", "END")
    }
    manifest["station_inventory"] = {
        "path": str(inventory_path.resolve()),
        "sha256": file_hashes(inventory_path)[0],
        "size_bytes": inventory_path.stat().st_size,
        "download_url": manifest["station_inventory_url"],
        "retrieved_at": datetime.now(UTC).isoformat(),
    }
    manifest["processing"] = {
        "accepted_temperature_dewpoint_quality_codes": ["1", "5"],
        "temperature_unit": "degrees Celsius",
        "timestamp_timezone": "UTC",
        "humidity": "Derived from observed temperature/dewpoint with Bolton 17.67/243.5 coefficients",
        "quality_reference": "https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf",
    }
    for year in years:
        url = f"{NOAA_BASE}/{year}/{STATION_ID}.csv"
        target = Path(root) / str(year) / f"{STATION_ID}.csv"
        row = {"year": year, "name": target.name, "download_url": url, "status": "pending"}
        manifest["files"].append(row)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(".part")
            with _open(url) as response, partial.open("wb") as stream:
                expected = int(response.headers["Content-Length"])
                etag = response.headers.get("ETag", "").strip('"')
                shutil.copyfileobj(response, stream)
            sha, md5 = file_hashes(partial)
            if partial.stat().st_size != expected or (len(etag) == 32 and md5 != etag):
                raise DataValidationError("NOAA size or ETag checksum mismatch")
            read_noaa_weather(partial)
            partial.replace(target)
            row.update(
                status="verified",
                path=str(target.resolve()),
                size_bytes=expected,
                sha256=sha,
                md5=md5,
                source_etag=etag,
                retrieved_at=datetime.now(UTC).isoformat(),
            )
        except Exception as exc:
            row.update(status="failed", error=str(exc))
            manifest["failures"].append({"url": url, "error": str(exc)})
        json_dump(manifest, manifest_path)
    manifest["status"] = "failed" if manifest["failures"] else "complete"
    json_dump(manifest, manifest_path)
    json_dump(manifest, "artifacts/reports/noaa-weather-download-manifest.json")
    if manifest["failures"]:
        raise DataUnavailableError(f"NOAA acquisition failed; see {manifest_path}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/raw/noaa_global_hourly")
    parser.add_argument("--years", nargs="+", type=int, default=list(range(2013, 2018)))
    acquire_noaa_weather(**vars(parser.parse_args()))
