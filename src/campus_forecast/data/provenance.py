"""Verify local source identity without treating a filename as provenance."""

from __future__ import annotations

import json
from pathlib import Path

from campus_forecast.data.download import DATASET_DOI, file_hashes
from campus_forecast.data.loader import supplemental_weather_path
from campus_forecast.utils import stable_hash


def source_provenance(root: str | Path, discovered: dict) -> dict:
    root = Path(root)
    files = []
    for kind, paths in discovered.items():
        if kind == "unknown":
            continue
        for path in paths:
            files.append(
                {
                    "modality": kind,
                    "path": str(path.resolve()),
                    "sha256": file_hashes(path)[0],
                    "size_bytes": path.stat().st_size,
                }
            )
    manifest_path = root / "metadata" / "acquisition-manifest.json"
    expected = {}
    manifest = {}
    extension_path = root / "metadata" / "weather-extension-manifest.json"
    extension = (
        json.loads(extension_path.read_text(encoding="utf-8")) if extension_path.exists() else {}
    )
    for entry in extension.get("files", []):
        if entry.get("status") == "verified":
            expected[str(supplemental_weather_path(root, entry).resolve())] = (
                entry["sha256"], entry["path"]
            )
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in manifest.get("files", []):
            if entry.get("status") != "verified":
                continue
            if entry.get("path"):
                recorded_archive = Path(entry["path"])
                expected[str(recorded_archive.resolve())] = (entry.get("sha256"), str(recorded_archive.resolve()))
            for child in entry.get("extracted_files", []):
                recorded = child["path"]
                identity = (child.get("sha256"), recorded)
                expected[str(Path(recorded).resolve())] = identity
                if entry.get("modality") and entry.get("file_id") and child.get("name"):
                    local = root / entry["modality"] / str(entry["file_id"]) / "extracted" / child["name"]
                    if local.resolve().is_relative_to(root.resolve()):
                        expected[str(local.resolve())] = identity
    verified = (
        bool(files)
        and manifest.get("dataset_doi") == DATASET_DOI
        and all(expected.get(row["path"], (None, None))[0] == row["sha256"] for row in files)
    )
    # Keep the acquisition identity of unchanged files after relocating a workspace.
    identity_files = (
        [{**row, "path": expected[row["path"]][1]} for row in files] if verified else files
    )
    return {
        "files": files,
        "fingerprint": stable_hash(identity_files),
        "verified_official_i_blend": verified,
        "origin": (
            "verified_i_blend_with_noaa_weather" if extension else "verified_official_i_blend"
        )
        if verified
        else "unverified_local_sources",
        "supplemental_weather": extension,
        "dataset_doi": DATASET_DOI if verified else None,
    }
