# SPDX-License-Identifier: MIT
"""Immutable run-addressed lens artifacts with a validated latest pointer."""

from __future__ import annotations

import json
import hashlib
import os
import re
import shutil
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any


ARTIFACT_MANIFEST_SCHEMA_VERSION = 2
_SAFE_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,127}")


def _safe_segment(value: str, label: str) -> str:
    if value in {".", ".."} or _SAFE_SEGMENT.fullmatch(value) is None:
        raise ValueError(f"invalid {label} {value!r}")
    return value


def model_slug(model_id: str) -> str:
    """Convert a Hugging Face-style repository ID to one safe directory."""
    parts = model_id.split("/")
    if not 1 <= len(parts) <= 2:
        raise ValueError(f"invalid model_id {model_id!r}")
    return "__".join(_safe_segment(part, "model_id component") for part in parts)


def artifact_variant_dir(root: str | Path, model_id: str, variant: str) -> Path:
    return Path(root) / model_slug(model_id) / _safe_segment(variant, "variant")


def artifact_run_dir(
    root: str | Path, model_id: str, variant: str, run_id: str
) -> Path:
    return artifact_variant_dir(root, model_id, variant) / "runs" / _safe_segment(
        run_id, "run_id"
    )


def artifact_lens_path(
    root: str | Path, model_id: str, variant: str, run_id: str
) -> Path:
    return artifact_run_dir(root, model_id, variant, run_id) / "lens.pt"


def artifact_shard_path(
    root: str | Path,
    model_id: str,
    variant: str,
    run_id: str,
    *,
    shard: int,
    n_shards: int,
) -> Path:
    if n_shards < 1:
        raise ValueError(f"n_shards must be >= 1, got {n_shards}")
    if not 0 <= shard < n_shards:
        raise ValueError(f"shard must be in [0, {n_shards}), got {shard}")
    return (
        artifact_run_dir(root, model_id, variant, run_id)
        / "shards"
        / f"shard-{shard}-of-{n_shards}.pt"
    )


def latest_manifest_path(root: str | Path, model_id: str, variant: str) -> Path:
    return artifact_variant_dir(root, model_id, variant) / "latest.json"


def write_json_atomic(path: str | Path, value: Mapping[str, Any]) -> Path:
    """Replace a JSON file atomically so readers never observe a partial write."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{uuid.uuid4().hex}.tmp"
    )
    try:
        temporary.write_text(json.dumps(dict(value), indent=2, sort_keys=True) + "\n")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def _validated_completed_lens(
    root: str | Path, model_id: str, variant: str, run_id: str
) -> Path:
    lens_path = artifact_lens_path(root, model_id, variant, run_id)
    if not lens_path.is_file():
        raise FileNotFoundError(f"lens artifact does not exist: {lens_path}")
    provenance_path = lens_path.parent / "provenance.json"
    if not provenance_path.is_file():
        raise FileNotFoundError(
            f"lens artifact has no provenance sidecar: {provenance_path}"
        )
    try:
        provenance = json.loads(provenance_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"cannot validate lens artifact provenance {provenance_path}"
        ) from exc
    if not isinstance(provenance, dict) or provenance.get("artifact_run_id") != run_id:
        raise RuntimeError(
            f"lens artifact provenance does not match run {run_id}: {provenance_path}"
        )
    return lens_path


def publish_latest(
    root: str | Path, model_id: str, variant: str, run_id: str
) -> Path:
    """Atomically point ``latest.json`` at an existing completed run."""
    try:
        _validated_completed_lens(root, model_id, variant, run_id)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"cannot publish incomplete lens artifact for run {run_id}"
        ) from exc

    manifest = {
        "schema_version": ARTIFACT_MANIFEST_SCHEMA_VERSION,
        "run_id": run_id,
        "lens_sha256": file_sha256(
            artifact_lens_path(root, model_id, variant, run_id)
        ),
    }
    return write_json_atomic(
        latest_manifest_path(root, model_id, variant), manifest
    )


def migrate_latest_manifest(
    root: str | Path, model_id: str, variant: str
) -> Path:
    """Explicitly upgrade a v1 run pointer to a content-bound v2 manifest."""
    manifest_path = latest_manifest_path(root, model_id, variant)
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read latest artifact manifest {manifest_path}") from exc
    if not isinstance(manifest, dict):
        raise RuntimeError(f"invalid latest artifact manifest {manifest_path}")
    if manifest.get("schema_version") == ARTIFACT_MANIFEST_SCHEMA_VERSION:
        run_id = manifest.get("run_id")
        if not isinstance(run_id, str):
            raise RuntimeError(f"latest artifact manifest has no run_id: {manifest_path}")
        lens_path = _validated_completed_lens(root, model_id, variant, run_id)
        if manifest.get("lens_sha256") != file_sha256(lens_path):
            raise RuntimeError("existing v2 manifest has an invalid lens hash")
        return manifest_path
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("run_id"), str):
        raise RuntimeError("only a valid v1 latest manifest can be migrated")
    return publish_latest(root, model_id, variant, manifest["run_id"])


def import_legacy_artifact(
    root: str | Path, model_id: str, variant: str
) -> tuple[Path, str]:
    """Copy a flat legacy lens into immutable run-addressed storage."""
    legacy_dir = artifact_variant_dir(root, model_id, variant)
    source = legacy_dir / "lens.pt"
    if not source.is_file():
        raise FileNotFoundError(f"legacy lens does not exist: {source}")
    digest = file_sha256(source)
    run_id = f"legacy-{digest.removeprefix('sha256:')[:16]}"
    destination = artifact_lens_path(root, model_id, variant, run_id)
    provenance_path = destination.parent / "provenance.json"
    source_provenance_path = legacy_dir / "provenance.json"
    source_provenance = {}
    if source_provenance_path.is_file():
        try:
            source_provenance = json.loads(source_provenance_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"cannot import legacy provenance {source_provenance_path}"
            ) from exc
        if not isinstance(source_provenance, dict):
            raise RuntimeError("legacy provenance must be a JSON object")
    imported_provenance = {
        **source_provenance,
        "artifact_run_id": run_id,
        "legacy_import": True,
        "source_artifact_sha256": digest,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if file_sha256(destination) != digest:
            raise RuntimeError("existing imported artifact has different content")
    else:
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
        try:
            shutil.copyfile(source, temporary)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    if provenance_path.exists():
        if json.loads(provenance_path.read_text()) != imported_provenance:
            raise RuntimeError("existing imported provenance does not match")
    else:
        write_json_atomic(provenance_path, imported_provenance)
    publish_latest(root, model_id, variant, run_id)
    return destination, run_id


def resolve_lens_artifact(
    root: str | Path,
    model_id: str,
    variant: str,
    *,
    run_id: str | None = None,
    allow_legacy: bool = False,
) -> tuple[Path, str | None]:
    """Resolve an explicit run or the validated latest completed run.

    The legacy fallback keeps artifacts created before run-addressed storage
    readable. It is used only when no latest manifest exists.
    """
    if run_id:
        return _validated_completed_lens(root, model_id, variant, run_id), run_id

    manifest_path = latest_manifest_path(root, model_id, variant)
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"cannot read latest artifact manifest {manifest_path}") from exc
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema_version") != ARTIFACT_MANIFEST_SCHEMA_VERSION
        ):
            raise RuntimeError(
                f"unsupported latest artifact manifest schema at {manifest_path}"
            )
        latest_run_id = manifest.get("run_id")
        if not isinstance(latest_run_id, str):
            raise RuntimeError(f"latest artifact manifest has no run_id: {manifest_path}")
        try:
            lens_path = _validated_completed_lens(
                root, model_id, variant, latest_run_id
            )
        except (FileNotFoundError, ValueError) as exc:
            raise RuntimeError(
                f"latest artifact manifest points to an incomplete run: "
                f"{latest_run_id}"
            ) from exc
        if manifest.get("lens_sha256") != file_sha256(lens_path):
            raise RuntimeError(
                f"latest artifact manifest hash does not match lens: {lens_path}"
            )
        return lens_path, latest_run_id

    legacy_path = artifact_variant_dir(root, model_id, variant) / "lens.pt"
    if allow_legacy and legacy_path.is_file():
        return legacy_path, None
    raise FileNotFoundError(
        f"no completed lens artifact for {model_id}/{variant}; "
        f"expected {manifest_path}"
    )


def lens_artifact_identity(
    path: str | Path, run_id: str | None
) -> dict[str, str | None]:
    """Identify every lens by immutable content, including imported legacy files."""
    return {"run_id": run_id, "lens_sha256": file_sha256(path)}


def file_sha256(path: str | Path) -> str:
    """Return a prefixed SHA-256 for an artifact file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"
