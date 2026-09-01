# SPDX-License-Identifier: MIT
"""Privacy and integrity checks for Hugging Face publishing metadata."""

from __future__ import annotations

import pytest

from rlens.checkpoints import CHECKPOINT_SPEC_SCHEMA_VERSION, checkpoint_run_id
from rlens.publishing import (
    assert_publish_metadata_safe,
    hub_run_prefix,
    legacy_run_id,
    legacy_run_spec,
    release_manifest,
    sanitize_legacy_provenance,
    sanitize_provenance,
    sanitize_run_spec,
)


def _run_spec():
    return {
        "schema_version": CHECKPOINT_SPEC_SCHEMA_VERSION,
        "model": {"id": "Qwen/tiny", "revision": "abc", "dtype": "bfloat16"},
        "data": {"prompt_digest": "sha256:prompts", "n_prompts_requested": 25},
        "fit": {"max_seq_len": 128, "n_shards": 5},
        "lens": {"variant": "r-lens", "rule_config": {"ln_scope": "residual"}},
        "software": {
            "jlens": {
                "version": "0.1.0",
                "direct_url": {
                    "url": "file:///root/private/jlens",
                    "vcs_info": {"commit_id": "deadbeef"},
                },
            },
            "torch": {"version": "2.13.0", "direct_url": None},
            "rules_source_sha256": "sha256:rules",
        },
        "runtime": {"gpu_requested": "H100", "device": "H100", "cuda": "13.0"},
    }


def test_publish_metadata_removes_modal_paths_and_install_urls():
    provenance = {
        "artifact_run_id": "a" * 16,
        "model_id": "Qwen/tiny",
        "variant": "r-lens",
        "n_prompts": 25,
        "shards": ["/out/Qwen__tiny/r-lens/private-shard.pt"],
        "note": "internal",
    }
    public = sanitize_provenance(provenance, "a" * 16)

    assert public["model_id"] == "Qwen/tiny"
    assert "shards" not in public
    assert "note" not in public

    spec = _run_spec()
    run_id = checkpoint_run_id(spec)
    public_spec = sanitize_run_spec(spec, run_id)
    assert public_spec["software"]["jlens"] == {
        "version": "0.1.0",
        "vcs_commit": "deadbeef",
    }
    assert "direct_url" not in public_spec["software"]["jlens"]


def test_run_spec_must_match_run_id():
    with pytest.raises(ValueError, match="does not match"):
        sanitize_run_spec(_run_spec(), "0" * 16)


def test_legacy_release_is_content_addressed_and_explicitly_incomplete():
    source_digest = "sha256:" + "a" * 64
    run_id = legacy_run_id(source_digest)
    public = sanitize_legacy_provenance(
        {
            "model_id": "Qwen/tiny",
            "variant": "r-lens",
            "shards": ["/out/private.pt"],
        },
        run_id,
        source_digest,
    )
    spec = legacy_run_spec(public, run_id, source_digest)

    assert run_id == "legacy-aaaaaaaaaaaaaaaa"
    assert public["legacy"] is True
    assert "shards" not in public
    assert spec["legacy"] is True
    assert spec["limitations"]


def test_legacy_run_id_requires_a_full_digest():
    with pytest.raises(ValueError, match="full SHA-256"):
        legacy_run_id("sha256:short")


@pytest.mark.parametrize(
    "metadata",
    [
        {"token": "hf_secret"},
        {"nested": {"api-key": "secret"}},
        {"path": "/out/private/lens.pt"},
        {"path": "file:///root/private"},
        {"path": r"C:\\private\\lens.pt"},
    ],
)
def test_private_metadata_is_rejected(metadata):
    with pytest.raises(ValueError):
        assert_publish_metadata_safe(metadata)


def test_release_manifest_contains_only_repository_relative_names():
    manifest = release_manifest(
        model_id="Qwen/tiny",
        variant="r-lens",
        run_id="a" * 16,
        files={"lens.pt": (123, "sha256:abc")},
    )

    assert hub_run_prefix("Qwen/tiny", "r-lens", "a" * 16) == (
        "Qwen__tiny/r-lens/runs/aaaaaaaaaaaaaaaa"
    )
    assert manifest["files"] == {
        "lens.pt": {"size": 123, "sha256": "sha256:abc"}
    }


def test_release_manifest_rejects_evaluation_and_summary_sidecars():
    for name in ("eval-ranks.json", "validation.json", "report.summary.json"):
        with pytest.raises(ValueError, match="non-allowlisted"):
            release_manifest(
                model_id="Qwen/tiny", variant="r-lens", run_id="a" * 16,
                files={"lens.pt": (1, "sha256:x"), name: (1, "sha256:y")},
            )
