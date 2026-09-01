# SPDX-License-Identifier: MIT
"""Checkpoint identity and resume-safety tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rlens.checkpoints import (
    CHECKPOINT_SPEC_SCHEMA_VERSION,
    checkpoint_run_id,
    prepare_checkpoint,
    prompt_digest,
)


def _checkpoint_spec(**overrides):
    base = {
        "schema_version": CHECKPOINT_SPEC_SCHEMA_VERSION,
        "model": {"id": "Qwen/tiny", "revision": "abc123", "dtype": "bfloat16"},
        "data": {"prompt_digest": "sha256:prompts", "n_prompts_requested": 25},
        "fit": {"max_seq_len": 128, "skip_first": 4, "n_shards": 5},
        "lens": {"rule_config": {"ln_scope": "residual"}},
        "software": {"jlens": {"version": "0.1.0"}},
    }
    base.update(overrides)
    return base


def test_checkpoint_fingerprint_is_canonical_and_configuration_sensitive(tmp_path):
    spec = _checkpoint_spec()
    reordered = {key: spec[key] for key in reversed(spec)}
    assert checkpoint_run_id(spec) == checkpoint_run_id(reordered)

    residual_path, residual_id = prepare_checkpoint(
        tmp_path, spec, shard=0, n_shards=5
    )
    resumed_path, resumed_id = prepare_checkpoint(
        tmp_path, reordered, shard=0, n_shards=5
    )
    all_rules = _checkpoint_spec(lens={"rule_config": {"ln_scope": "all"}})
    all_path, all_id = prepare_checkpoint(tmp_path, all_rules, shard=0, n_shards=5)

    assert (resumed_path, resumed_id) == (residual_path, residual_id)
    assert residual_id != all_id
    assert residual_path != all_path
    assert (tmp_path / residual_id / "run-spec.json").exists()
    assert (tmp_path / all_id / "run-spec.json").exists()


def test_checkpoint_fingerprint_changes_with_prompt_or_fit_settings():
    baseline = checkpoint_run_id(_checkpoint_spec())
    different_prompts = _checkpoint_spec(
        data={"prompt_digest": "sha256:different", "n_prompts_requested": 25}
    )
    different_length = _checkpoint_spec(
        fit={"max_seq_len": 256, "skip_first": 4, "n_shards": 5}
    )

    assert checkpoint_run_id(different_prompts) != baseline
    assert checkpoint_run_id(different_length) != baseline


def test_checkpoint_resume_rejects_missing_or_mismatched_spec(tmp_path):
    spec = _checkpoint_spec()
    checkpoint, run_id = prepare_checkpoint(tmp_path, spec, shard=0, n_shards=5)
    spec_path = tmp_path / run_id / "run-spec.json"

    Path(checkpoint).touch()
    spec_path.unlink()
    with pytest.raises(RuntimeError, match="run-spec.json is missing"):
        prepare_checkpoint(tmp_path, spec, shard=0, n_shards=5)

    spec_path.write_text(json.dumps(_checkpoint_spec(model={"id": "wrong"})))
    with pytest.raises(RuntimeError, match="specification mismatch"):
        prepare_checkpoint(tmp_path, spec, shard=0, n_shards=5)


def test_prompt_digest_preserves_order_and_boundaries():
    assert prompt_digest(["ab", "c"]) != prompt_digest(["a", "bc"])
    assert prompt_digest(["a", "b"]) != prompt_digest(["b", "a"])
