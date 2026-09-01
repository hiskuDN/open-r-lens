# SPDX-License-Identifier: MIT
"""Build privacy-safe Hugging Face release metadata for completed lens runs."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rlens.artifacts import artifact_run_dir
from rlens.checkpoints import checkpoint_run_id


PUBLIC_PROVENANCE_KEYS = (
    "artifact_run_id",
    "model_id",
    "variant",
    "rules_preset",
    "rules",
    "n_prompts_requested",
    "n_prompts",
    "n_shards",
    "dim_batch",
    "max_seq_len",
    "skip_first",
    "source_layers",
    "target_layer",
    "corpus",
    "gpu",
    "replicating",
)
_SENSITIVE_KEYS = {
    "access_token",
    "api_key",
    "authorization",
    "credential",
    "password",
    "secret",
    "token",
}
_WINDOWS_ABSOLUTE_PATH = re.compile(r"^[A-Za-z]:[\\/]")
RELEASE_PAYLOAD_FILES = frozenset(
    {"lens.pt", "provenance.json", "run-spec.json", "README.md"}
)


def json_bytes(value: Any) -> bytes:
    """Encode deterministic, human-readable JSON."""
    return (
        json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def assert_publish_metadata_safe(value: Any, *, location: str = "metadata") -> None:
    """Reject credentials and machine-local paths from publishable metadata."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).lower().replace("-", "_")
            if normalized in _SENSITIVE_KEYS:
                raise ValueError(f"sensitive key {key!r} in {location}")
            assert_publish_metadata_safe(item, location=f"{location}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            assert_publish_metadata_safe(item, location=f"{location}[{index}]")
    elif isinstance(value, str):
        lowered = value.lower()
        if value.startswith("/") or lowered.startswith("file:"):
            raise ValueError(f"machine-local path in {location}")
        if _WINDOWS_ABSOLUTE_PATH.match(value):
            raise ValueError(f"machine-local path in {location}")


def sanitize_provenance(provenance: Mapping[str, Any], run_id: str) -> dict[str, Any]:
    """Copy only public provenance fields and remove Modal shard paths."""
    if provenance.get("artifact_run_id") != run_id:
        raise ValueError("artifact provenance does not match the requested run")
    public = {
        key: provenance[key]
        for key in PUBLIC_PROVENANCE_KEYS
        if key in provenance
    }
    public["artifact_run_id"] = run_id
    public = json.loads(json_bytes(public))
    assert_publish_metadata_safe(public, location="provenance")
    return public


def legacy_run_id(source_sha256: str) -> str:
    """Content address for an artifact created before run specifications."""
    prefix = "sha256:"
    digest = source_sha256.removeprefix(prefix)
    if not source_sha256.startswith(prefix) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("legacy artifact requires a full SHA-256 digest")
    return f"legacy-{digest[:16]}"


def sanitize_legacy_provenance(
    provenance: Mapping[str, Any], run_id: str, source_sha256: str
) -> dict[str, Any]:
    """Label incomplete historical provenance without local shard paths."""
    public = {
        key: provenance[key]
        for key in PUBLIC_PROVENANCE_KEYS
        if key in provenance and key != "artifact_run_id"
    }
    public.update(
        {
            "artifact_run_id": run_id,
            "legacy": True,
            "run_spec_available": False,
            "source_artifact_sha256": source_sha256,
        }
    )
    public = json.loads(json_bytes(public))
    assert_publish_metadata_safe(public, location="legacy_provenance")
    return public


def legacy_run_spec(
    provenance: Mapping[str, Any], run_id: str, source_sha256: str
) -> dict[str, Any]:
    """State exactly what is and is not known about a historical fit."""
    spec = {
        "schema_version": 1,
        "run_id": run_id,
        "legacy": True,
        "source_artifact_sha256": source_sha256,
        "known_provenance": dict(provenance),
        "limitations": [
            "This fit predates content-addressed checkpoint specifications.",
            "Its exact prompt digest and dependency identities may be unavailable.",
        ],
    }
    assert_publish_metadata_safe(spec, location="legacy_run_spec")
    return spec


def _selected(source: Mapping[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: source[key] for key in keys if key in source}


def sanitize_run_spec(spec: Mapping[str, Any], run_id: str) -> dict[str, Any]:
    """Remove installation URLs and retain the fields needed to reproduce a fit."""
    if checkpoint_run_id(spec) != run_id:
        raise ValueError("checkpoint specification does not match the artifact run ID")

    software = {}
    for package, identity in spec.get("software", {}).items():
        if package == "rules_source_sha256":
            software[package] = identity
            continue
        if not isinstance(identity, Mapping):
            continue
        public_identity = _selected(identity, ("version",))
        direct_url = identity.get("direct_url")
        if isinstance(direct_url, Mapping):
            vcs_info = direct_url.get("vcs_info")
            if isinstance(vcs_info, Mapping) and isinstance(
                vcs_info.get("commit_id"), str
            ):
                public_identity["vcs_commit"] = vcs_info["commit_id"]
        software[package] = public_identity

    public = {
        "schema_version": spec.get("schema_version"),
        "model": _selected(
            spec.get("model", {}),
            (
                "id",
                "revision",
                "config_sha256",
                "tokenizer_revision",
                "n_layers",
                "d_model",
                "dtype",
            ),
        ),
        "data": _selected(
            spec.get("data", {}),
            ("corpus", "seed", "n_prompts_requested", "prompt_digest"),
        ),
        "fit": _selected(
            spec.get("fit", {}),
            (
                "source_layers",
                "target_layer",
                "dim_batch",
                "max_seq_len",
                "skip_first",
                "checkpoint_every",
                "n_shards",
            ),
        ),
        "lens": _selected(
            spec.get("lens", {}),
            ("variant", "rule_config", "rule_provenance"),
        ),
        "software": software,
        "runtime": _selected(
            spec.get("runtime", {}),
            ("gpu_requested", "device", "cuda"),
        ),
    }
    public = json.loads(json_bytes(public))
    assert_publish_metadata_safe(public, location="run_spec")
    return public


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def bytes_sha256(value: bytes) -> str:
    return f"sha256:{hashlib.sha256(value).hexdigest()}"


def hub_run_prefix(model_id: str, variant: str, run_id: str) -> str:
    """Repository-relative directory for one immutable run."""
    return artifact_run_dir(".", model_id, variant, run_id).as_posix()


def release_manifest(
    *,
    model_id: str,
    variant: str,
    run_id: str,
    files: Mapping[str, tuple[int, str]],
    legacy: bool = False,
) -> dict[str, Any]:
    """Describe the exact allowlisted files in a Hub release commit."""
    unexpected = set(files) - RELEASE_PAYLOAD_FILES
    if unexpected:
        raise ValueError(f"release contains non-allowlisted files: {sorted(unexpected)}")
    manifest = {
        "schema_version": 1,
        "model_id": model_id,
        "variant": variant,
        "run_id": run_id,
        "legacy": legacy,
        "files": {
            name: {"size": size, "sha256": digest}
            for name, (size, digest) in sorted(files.items())
        },
    }
    assert_publish_metadata_safe(manifest, location="release_manifest")
    return manifest


def run_readme(
    model_id: str, variant: str, run_id: str, *, legacy: bool = False
) -> bytes:
    """Small per-run card that does not disclose local infrastructure."""
    return (
        f"# Open R-Lens artifact\n\n"
        f"Model: `{model_id}`  \n"
        f"Variant: `{variant}`  \n"
        f"Run ID: `{run_id}`  \n"
        f"Legacy: `{'yes' if legacy else 'no'}`\n\n"
        "`manifest.json` contains file sizes and SHA-256 digests. "
        "`run-spec.json` and `provenance.json` contain the sanitized metadata "
        "available for this fit.\n"
    ).encode("utf-8")
