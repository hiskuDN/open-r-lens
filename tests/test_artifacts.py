# SPDX-License-Identifier: MIT
"""Run-addressed artifact path and latest-manifest tests."""

from __future__ import annotations

import json

import pytest

from rlens.artifacts import (
    artifact_lens_path,
    artifact_shard_path,
    import_legacy_artifact,
    latest_manifest_path,
    lens_artifact_identity,
    migrate_latest_manifest,
    publish_latest,
    resolve_lens_artifact,
)


def _create_lens(tmp_path, run_id: str):
    path = artifact_lens_path(tmp_path, "Qwen/tiny", "r-lens", run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    (path.parent / "provenance.json").write_text(
        json.dumps({"artifact_run_id": run_id})
    )
    return path


def test_artifacts_are_isolated_by_run_id(tmp_path):
    first = artifact_lens_path(tmp_path, "Qwen/tiny", "r-lens", "a" * 16)
    second = artifact_lens_path(tmp_path, "Qwen/tiny", "r-lens", "b" * 16)
    shard = artifact_shard_path(
        tmp_path,
        "Qwen/tiny",
        "r-lens",
        "a" * 16,
        shard=2,
        n_shards=4,
    )

    assert first != second
    assert shard.parent == first.parent / "shards"
    assert shard.name == "shard-2-of-4.pt"


def test_latest_manifest_selects_completed_run_and_can_advance(tmp_path):
    first = _create_lens(tmp_path, "a" * 16)
    second = _create_lens(tmp_path, "b" * 16)

    publish_latest(tmp_path, "Qwen/tiny", "r-lens", "a" * 16)
    assert resolve_lens_artifact(tmp_path, "Qwen/tiny", "r-lens") == (
        first,
        "a" * 16,
    )
    assert resolve_lens_artifact(
        tmp_path, "Qwen/tiny", "r-lens", run_id="b" * 16
    ) == (second, "b" * 16)

    publish_latest(tmp_path, "Qwen/tiny", "r-lens", "b" * 16)
    assert resolve_lens_artifact(tmp_path, "Qwen/tiny", "r-lens") == (
        second,
        "b" * 16,
    )


def test_latest_manifest_fails_closed(tmp_path):
    manifest = latest_manifest_path(tmp_path, "Qwen/tiny", "r-lens")
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"schema_version": 1, "run_id": "a" * 16}))

    with pytest.raises(RuntimeError, match="unsupported latest"):
        resolve_lens_artifact(tmp_path, "Qwen/tiny", "r-lens")
    with pytest.raises(FileNotFoundError, match="cannot publish incomplete"):
        publish_latest(tmp_path, "Qwen/tiny", "r-lens", "b" * 16)


def test_v1_manifest_requires_explicit_content_hash_migration(tmp_path):
    lens = _create_lens(tmp_path, "a" * 16)
    manifest = latest_manifest_path(tmp_path, "Qwen/tiny", "r-lens")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"schema_version": 1, "run_id": "a" * 16}))

    migrate_latest_manifest(tmp_path, "Qwen/tiny", "r-lens")

    document = json.loads(manifest.read_text())
    assert document["schema_version"] == 2
    assert document["lens_sha256"] == lens_artifact_identity(lens, "a" * 16)["lens_sha256"]
    assert resolve_lens_artifact(tmp_path, "Qwen/tiny", "r-lens") == (lens, "a" * 16)


def test_latest_manifest_detects_lens_replacement(tmp_path):
    lens = _create_lens(tmp_path, "a" * 16)
    publish_latest(tmp_path, "Qwen/tiny", "r-lens", "a" * 16)
    lens.write_bytes(b"replaced")

    with pytest.raises(RuntimeError, match="hash does not match"):
        resolve_lens_artifact(tmp_path, "Qwen/tiny", "r-lens")


def test_run_requires_matching_provenance(tmp_path):
    run_id = "a" * 16
    lens = artifact_lens_path(tmp_path, "Qwen/tiny", "r-lens", run_id)
    lens.parent.mkdir(parents=True)
    lens.touch()

    with pytest.raises(FileNotFoundError, match="no provenance sidecar"):
        resolve_lens_artifact(
            tmp_path, "Qwen/tiny", "r-lens", run_id=run_id
        )

    (lens.parent / "provenance.json").write_text(
        json.dumps({"artifact_run_id": "b" * 16})
    )
    with pytest.raises(RuntimeError, match="does not match"):
        resolve_lens_artifact(
            tmp_path, "Qwen/tiny", "r-lens", run_id=run_id
        )


def test_legacy_lens_requires_explicit_import_mode(tmp_path):
    legacy = tmp_path / "Qwen__tiny" / "r-lens" / "lens.pt"
    legacy.parent.mkdir(parents=True)
    legacy.touch()

    with pytest.raises(FileNotFoundError):
        resolve_lens_artifact(tmp_path, "Qwen/tiny", "r-lens")
    assert resolve_lens_artifact(
        tmp_path, "Qwen/tiny", "r-lens", allow_legacy=True
    ) == (
        legacy,
        None,
    )


def test_legacy_import_is_explicit_content_addressed_and_idempotent(tmp_path):
    legacy = tmp_path / "Qwen__tiny" / "r-lens" / "lens.pt"
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b"legacy lens")
    (legacy.parent / "provenance.json").write_text(json.dumps({"model_id": "Qwen/tiny"}))

    imported, run_id = import_legacy_artifact(tmp_path, "Qwen/tiny", "r-lens")
    second, second_run = import_legacy_artifact(tmp_path, "Qwen/tiny", "r-lens")

    assert (imported, run_id) == (second, second_run)
    assert imported.read_bytes() == b"legacy lens"
    assert run_id.startswith("legacy-")
    assert resolve_lens_artifact(tmp_path, "Qwen/tiny", "r-lens") == (imported, run_id)


def test_lens_artifact_identity_always_uses_content_hash(tmp_path):
    lens = tmp_path / "lens.pt"
    lens.write_bytes(b"lens")

    assert lens_artifact_identity(lens, "a" * 16) == {
        "run_id": "a" * 16,
        "lens_sha256": "sha256:812b9215cd2f0e7ea41f32a8416803de2bcfaed16c43ae540afc65a218a3da0e",
    }
    legacy = lens_artifact_identity(lens, None)
    assert legacy["run_id"] is None
    assert legacy["lens_sha256"].startswith("sha256:")


@pytest.mark.parametrize("value", ["../escape", "two/slashes", ".."])
def test_artifact_path_rejects_unsafe_segments(tmp_path, value):
    with pytest.raises(ValueError):
        artifact_lens_path(tmp_path, "Qwen/tiny", value, "a" * 16)
    with pytest.raises(ValueError):
        artifact_lens_path(tmp_path, "Qwen/tiny", "r-lens", value)


def test_artifact_path_rejects_unsafe_model_id(tmp_path):
    with pytest.raises(ValueError):
        artifact_lens_path(tmp_path, "../tiny", "r-lens", "a" * 16)
