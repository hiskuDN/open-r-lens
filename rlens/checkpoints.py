# SPDX-License-Identifier: MIT
"""Content-addressed checkpoint paths for reproducible lens fits."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


CHECKPOINT_SPEC_SCHEMA_VERSION = 1


def canonical_json(value: Any) -> str:
    """Serialize JSON data deterministically for hashing and comparison."""
    return json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def prompt_digest(prompts: Sequence[str]) -> str:
    """Hash an ordered prompt list without ambiguous string concatenation."""
    digest = hashlib.sha256()
    for prompt in prompts:
        encoded = prompt.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return f"sha256:{digest.hexdigest()}"


def checkpoint_run_id(spec: Mapping[str, Any]) -> str:
    """Short content address for a complete checkpoint specification."""
    encoded = canonical_json(dict(spec)).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def prepare_checkpoint(
    root: str | Path,
    spec: Mapping[str, Any],
    *,
    shard: int,
    n_shards: int,
) -> tuple[str, str]:
    """Return a safe checkpoint path and persist its exact run specification.

    A checkpoint is resumed only from the directory addressed by the full
    specification. The sidecar comparison is intentionally retained even
    though the directory includes a hash: it catches corruption, accidental
    edits, and future fingerprint/schema mistakes.
    """
    if n_shards < 1:
        raise ValueError(f"n_shards must be >= 1, got {n_shards}")
    if not 0 <= shard < n_shards:
        raise ValueError(f"shard must be in [0, {n_shards}), got {shard}")

    normalized = json.loads(canonical_json(dict(spec)))
    if normalized.get("schema_version") != CHECKPOINT_SPEC_SCHEMA_VERSION:
        raise ValueError(
            "checkpoint spec has schema_version="
            f"{normalized.get('schema_version')!r}; expected "
            f"{CHECKPOINT_SPEC_SCHEMA_VERSION}"
        )

    run_id = checkpoint_run_id(normalized)
    run_dir = Path(root) / run_id
    spec_path = run_dir / "run-spec.json"
    checkpoint_path = run_dir / f"shard-{shard}-of-{n_shards}.pt"
    run_dir.mkdir(parents=True, exist_ok=True)

    if checkpoint_path.exists() and not spec_path.exists():
        raise RuntimeError(
            f"refusing to resume {checkpoint_path}: its run-spec.json is missing"
        )

    if spec_path.exists():
        try:
            existing = json.loads(spec_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"cannot validate checkpoint spec at {spec_path}") from exc
        if canonical_json(existing) != canonical_json(normalized):
            raise RuntimeError(
                f"checkpoint specification mismatch in content-addressed run {run_id}"
            )
    else:
        # Multiple shards may initialize the same run concurrently. Each writes
        # identical content through its own temporary path; os.replace keeps the
        # visible sidecar complete.
        temporary = spec_path.with_name(f".{spec_path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(normalized, indent=2, sort_keys=True) + "\n")
            os.replace(temporary, spec_path)
        finally:
            temporary.unlink(missing_ok=True)

    # Re-read after a possible concurrent replace before allowing a resume.
    persisted = json.loads(spec_path.read_text())
    if canonical_json(persisted) != canonical_json(normalized):
        raise RuntimeError(f"checkpoint spec changed concurrently at {spec_path}")

    return str(checkpoint_path), run_id
