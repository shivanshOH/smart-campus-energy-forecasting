"""Reproducible acquisition from the public I-BLEND Figshare collection.

No substitute data or guessed file identifiers are used. A failed acquisition
always writes a manifest before raising an error, including the official URLs
needed to retry or supply files manually.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import stat
import tarfile
import time
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from campus_forecast.exceptions import DataUnavailableError, DataValidationError
from campus_forecast.utils import json_dump

COLLECTION_ID = 3893581
DATASET_DOI = "10.6084/m9.figshare.c.3893581"
API = "https://api.figshare.com/v2"
API_V3 = "https://api.figshare.com/v3"
COLLECTION_URL = f"https://figshare.com/collections/I-BLEND/{COLLECTION_ID}"
OFFICIAL_ITEMS = (6007637, 6007649, 6007652, 6007634)
MODALITIES = ("energy", "occupancy", "weather", "calendar", "metadata")


def _metadata(paths: tuple[str, ...], attempts: list[dict]) -> tuple[dict, str]:
    """Prefer V3, retaining failures and the successful schema version explicitly."""
    for url in paths:
        try:
            payload = _json(url, retries=0)
            if not isinstance(payload, dict):
                raise DataValidationError("Expected an object in metadata response")
            attempts.append({"url": url, "status": "retrieved"})
            return payload, url
        except Exception as exc:
            attempts.append({"url": url, "status": "failed", "error": str(exc)})
    raise DataUnavailableError(f"Metadata unavailable from {paths}")


def normalize_item(payload: dict, url: str) -> dict:
    """V3 stores descriptive metadata in fields; file objects remain top-level."""
    item = dict(payload)
    if "/v3/" in url:
        fields = payload.get("fields", {})
        item["title"] = fields.get("title", "")
        item["description"] = fields.get("description", "")
    if not isinstance(item.get("files"), list):
        raise DataValidationError("Item metadata has no file inventory")
    return item


def _open(url: str):
    return urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "campus-energy-research/0.1"}),
        timeout=60,
    )


def _json(url: str, retries: int = 2) -> Any:
    for attempt in range(retries + 1):
        try:
            with _open(url) as response:
                return json.load(response)
        except Exception:
            if attempt == retries:
                raise
            time.sleep(attempt + 1)


def classify(name: str, description: str = "") -> str:
    """Use source labels, retaining unclassified documentation as metadata."""
    text = (name + " " + description).lower()
    for kind, tokens in (
        ("occupancy", ("occupancy", "snmp", "wifi")),
        ("weather", ("weather", "humidity", "temperature")),
        ("calendar", ("calendar", "calender", "academic schedule")),
        ("energy", ("energy", "electrical", "power")),
    ):
        if any(token in text for token in tokens):
            return kind
    return "metadata"


def file_hashes(path: Path) -> tuple[str, str]:
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest(), md5.hexdigest()


def _safe_member(name: str, destination: Path) -> Path:
    # Reject Windows drive/UNC names even when running on another OS.
    normalized = name.replace("\\", "/")
    member = PurePosixPath(normalized)
    if member.is_absolute() or ".." in member.parts or ":" in normalized:
        raise DataValidationError(f"Unsafe archive member: {name}")
    target = destination.joinpath(*member.parts).resolve()
    if not target.is_relative_to(destination.resolve()):
        raise DataValidationError(f"Archive member escapes destination: {name}")
    return target


def safe_extract(path: Path, destination: Path, *, max_bytes: int = 20 * 1024**3) -> list[dict]:
    """Extract regular files only, with traversal, link and size protection."""
    extracted = []
    entries = []
    archive = None
    if zipfile.is_zipfile(path):
        archive = zipfile.ZipFile(path)
        for entry in archive.infolist():
            if stat.S_ISLNK(entry.external_attr >> 16):
                archive.close()
                raise DataValidationError("Archive contains a symbolic link")
            entries.append((entry.filename, entry.file_size, entry.is_dir(), entry))
    elif tarfile.is_tarfile(path):
        archive = tarfile.open(path)
        for entry in archive.getmembers():
            if not (entry.isfile() or entry.isdir()):
                archive.close()
                raise DataValidationError("Archive contains a link or special file")
            entries.append((entry.name, entry.size, entry.isdir(), entry))
    else:
        return []
    try:
        if sum(size for _, size, _, _ in entries) > max_bytes:
            raise DataValidationError("Archive exceeds extraction size limit")
        # Validate the complete index before writing any member.
        targets = [_safe_member(name, destination) for name, _, _, _ in entries]
        if len(targets) != len(set(targets)):
            raise DataValidationError("Archive contains duplicate member paths")
        for (name, _, is_dir, entry), target in zip(entries, targets, strict=True):
            if is_dir:
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = (
                archive.open(entry)
                if isinstance(archive, zipfile.ZipFile)
                else archive.extractfile(entry)
            )
            with source, target.open("wb") as stream:
                shutil.copyfileobj(source, stream)
            sha, _ = file_hashes(target)
            extracted.append(
                {
                    "name": name,
                    "path": str(target),
                    "size_bytes": target.stat().st_size,
                    "sha256": sha,
                }
            )
    finally:
        archive.close()
    return extracted


def acquire_i_blend(
    root: str | Path = "data/raw/i_blend",
    manifest_path: str | Path = "artifacts/reports/i-blend-download-manifest.json",
) -> dict:
    root = Path(root)
    for kind in MODALITIES:
        (root / kind).mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "dataset_doi": DATASET_DOI,
        "paper_doi": "10.1038/sdata.2019.15",
        "collection_id": COLLECTION_ID,
        "retrieved_at": datetime.now(UTC).isoformat(),
        "collection_url": COLLECTION_URL,
        "metadata_url": f"{API}/collections/{COLLECTION_ID}",
        "files": [],
        "failures": [],
        "metadata_attempts": [],
        "status": "in_progress",
    }
    try:
        try:
            collection, collection_url = _metadata(
                (f"{API_V3}/collections/{COLLECTION_ID}", manifest["metadata_url"]),
                manifest["metadata_attempts"],
            )
            manifest["collection_metadata"] = collection
            manifest["metadata_url"] = collection_url
            json_dump(collection, root / "metadata" / "collection.json")
        except DataUnavailableError:
            manifest["collection_inventory_source"] = "User-supplied official item identifiers"
        articles = []
        page = 1
        try:
            version = "v3" if "/v3/" in manifest["metadata_url"] else "v2"
            resource = "items" if version == "v3" else "articles"
            while True:
                url = f"https://api.figshare.com/{version}/collections/{COLLECTION_ID}/{resource}?page_size=100&page={page}"
                batch = _json(url, retries=0)
                if not isinstance(batch, list):
                    raise DataValidationError("Collection inventory must be a list")
                articles.extend(batch)
                if len(batch) < 100:
                    break
                page += 1
        except Exception as exc:
            manifest["metadata_attempts"].append({"url": url, "error": str(exc)})
        # Each supplied item is still independently verified against its official metadata.
        known = {item["id"] for item in articles}
        articles.extend({"id": item} for item in OFFICIAL_ITEMS if item not in known)
        manifest["articles"] = articles
        for item in articles:
            article_url = f"{API}/articles/{item['id']}"
            try:
                payload, article_url = _metadata(
                    (f"{API_V3}/items/{item['id']}", article_url),
                    manifest["metadata_attempts"],
                )
                article = normalize_item(payload, article_url)
                if "/v3/" in article_url:
                    # Detail responses contain at most ten files. Enumerate the full inventory.
                    article["files"] = []
                    page = 1
                    while True:
                        batch = _json(f"{article_url}/files?page_size=100&page={page}")
                        article["files"].extend(batch)
                        if len(batch) < 100:
                            break
                        page += 1
                json_dump(article, root / "metadata" / f"article-{item['id']}.json")
                for source in article.get("files", []):
                    name = source["name"]
                    if Path(name).name != name or ":" in name or "\\" in name:
                        raise DataValidationError(f"Unsafe source filename: {name}")
                    kind = classify(name, article.get("title", ""))
                    target = root / kind / str(source["id"]) / name
                    row = {
                        "article_id": item["id"],
                        "item_doi": article.get("doi"),
                        "metadata_url": article_url,
                        "official_item_url": article.get("url_public_html"),
                        "file_id": source["id"],
                        "name": name,
                        "description": article.get("description", ""),
                        "modality": kind,
                        "format": Path(name).suffix,
                        "download_url": source.get("download_url"),
                        "size_bytes": source.get("size"),
                        "source_md5": source.get("computed_md5"),
                        "sha256": None,
                        "retrieved_at": None,
                        "extraction_status": "not_attempted",
                        "status": "pending",
                    }
                    manifest["files"].append(row)
                    try:
                        if not row["download_url"]:
                            raise DataUnavailableError("Source has no public download URL")
                        target.parent.mkdir(parents=True, exist_ok=True)
                        partial = target.with_name(target.name + ".part")
                        if not target.exists():
                            with (
                                _open(row["download_url"]) as response,
                                partial.open("wb") as stream,
                            ):
                                shutil.copyfileobj(response, stream, length=1024 * 1024)
                            candidate = partial
                        else:
                            candidate = target
                        sha, md5 = file_hashes(candidate)
                        if candidate.stat().st_size != row["size_bytes"]:
                            raise DataValidationError(
                                "Downloaded file size disagrees with Figshare metadata"
                            )
                        if row["source_md5"] and md5.lower() != row["source_md5"].lower():
                            raise DataValidationError(
                                "Downloaded file MD5 disagrees with Figshare metadata"
                            )
                        if candidate == partial:
                            partial.replace(target)
                        row.update(
                            sha256=sha, path=str(target), retrieved_at=datetime.now(UTC).isoformat()
                        )
                        row["extracted_files"] = safe_extract(target, target.parent / "extracted")
                        row["extraction_status"] = (
                            "extracted" if row["extracted_files"] else "not_archive"
                        )
                        row["status"] = "verified"
                    except Exception as exc:
                        row.update(status="failed", error=str(exc))
                        manifest["failures"].append(
                            {"name": name, "url": row["download_url"], "error": str(exc)}
                        )
                    json_dump(manifest, manifest_path)
            except Exception as exc:
                manifest["failures"].append({"url": article_url, "error": str(exc)})
        if not manifest["files"]:
            raise DataUnavailableError("Collection yielded no downloadable files")
    except Exception as exc:
        manifest["failures"].append({"url": manifest["metadata_url"], "error": str(exc)})
    manifest["status"] = "failed" if manifest["failures"] else "complete"
    if not manifest["files"]:
        manifest["failures"].insert(
            0,
            {
                "url": manifest["metadata_url"],
                "error": "No downloadable files were resolved through the collection or official items",
            },
        )
        manifest["unavailable_modalities"] = list(MODALITIES)
        manifest["file_inventory_status"] = (
            "unknown: collection metadata could not be retrieved; no file names or sizes guessed"
        )
    json_dump(manifest, manifest_path)
    json_dump(manifest, root / "metadata" / "acquisition-manifest.json")
    if manifest["failures"]:
        raise DataUnavailableError(
            f"I-BLEND acquisition failed. See {manifest_path}; manual source: {COLLECTION_URL}"
        )
    return manifest
