# SPDX-License-Identifier: MIT
"""Tests for original-activation, null-adjusted concept evidence."""

from types import SimpleNamespace

import pytest
import torch

from rlens.readout import (
    NULL_PROFILE_SCHEMA, NullProfileAccumulator, compare_concept_evidence,
    concept_evidence, concept_token_ids, readable_top_tokens, target_trace,
    token_text, validate_null_profile,
)


class Tokenizer:
    pieces = {
        0: "<pad>", 1: " hello", 2: "hello", 3: "\n", 4: "\ufffd",
        5: "world", 6: " the", 7: " רעיון", 8: " idea", 9: ".",
    }
    raw = {**pieces, 4: "<0xFF>"}
    all_special_ids = [0]

    def decode(self, ids, **_kwargs):
        return "".join(self.pieces[int(token_id)] for token_id in ids)

    def convert_ids_to_tokens(self, token_id):
        return self.raw[int(token_id)]

    def __call__(self, text, **_kwargs):
        exact = {piece: token_id for token_id, piece in self.pieces.items()}
        if text in exact:
            return SimpleNamespace(input_ids=[exact[text]])
        words = text.split()
        mapping = {"hello": 2, "world": 5, "the": 6, "רעיון": 7, "idea": 8}
        return SimpleNamespace(input_ids=[mapping[word.casefold()] for word in words
                                          if word.casefold() in mapping])


def logits(**scores):
    values = torch.full((1, len(Tokenizer.pieces)), -8.0)
    for token_id, score in scores.items():
        values[0, int(token_id)] = score
    return values


def profile(layers=(0, 1), *, calibrated=True):
    vocabulary = len(Tokenizer.pieces)
    return {
        "schema": NULL_PROFILE_SCHEMA,
        "metadata": {"model_id": "tiny", "variant": "r-lens",
                     "lens_sha256": "sha256:lens"},
        "layers": list(layers), "vocabulary_size": vocabulary,
        "selection": {"threshold_z": 2.0} if calibrated else {},
        "statistics": {
            layer: {"count": 10,
                    "mean_log_probability": torch.full((vocabulary,), -5.0),
                    "std_log_probability": torch.ones(vocabulary)}
            for layer in layers
        },
    }


def test_token_presentation_filters_only_unreadable_noise():
    tokenizer = Tokenizer()
    assert token_text(tokenizer, 0) is None
    assert token_text(tokenizer, 3) is None
    assert token_text(tokenizer, 4) is None
    assert token_text(tokenizer, 6)["concept"] == "the"
    assert token_text(tokenizer, 7)["concept"] == "רעיון"


def test_readable_tokens_deduplicate_whitespace_forms():
    entries = readable_top_tokens(
        logits(**{"0": 10, "4": 9, "1": 8, "2": 7, "5": 6}),
        Tokenizer(), 2,
    )
    assert [entry["concept"] for entry in entries] == ["hello", "world"]
    assert entries[0]["rank"] == 3
    assert concept_token_ids(Tokenizer(), entries[0]) == [1, 2]


def test_null_accumulator_computes_sample_statistics():
    accumulator = NullProfileAccumulator([0], 3)
    accumulator.update(0, torch.tensor([[2.0, 1.0, 0.0]]))
    accumulator.update(0, torch.tensor([[0.0, 1.0, 2.0]]))
    result = accumulator.finalize(metadata={"lens_sha256": "sha256:x"})
    assert result["schema"] == NULL_PROFILE_SCHEMA
    assert result["statistics"][0]["count"] == 2
    assert torch.all(result["statistics"][0]["std_log_probability"] >= 0)


def test_profile_validation_fails_closed_on_identity_or_shape():
    with pytest.raises(ValueError, match="identity mismatch"):
        validate_null_profile(
            profile(), layers=[0, 1], vocabulary_size=len(Tokenizer.pieces),
            expected_identity={"lens_sha256": "sha256:other"},
        )
    with pytest.raises(ValueError, match="layers"):
        validate_null_profile(profile(), layers=[0],
                              vocabulary_size=len(Tokenizer.pieces))


def test_evidence_uses_all_layers_and_keeps_generic_and_cross_script_tokens():
    result = concept_evidence(
        {0: logits(**{"8": 8, "6": 7}), 1: logits(**{"7": 8, "5": 7})},
        [0, 1], Tokenizer(), profile(), prompt="hello world",
        candidate_pool=6, limit=8,
        expected_identity={"model_id": "tiny", "variant": "r-lens",
                           "lens_sha256": "sha256:lens"},
    )
    by_concept = {row["concept"]: row for row in result["evidence"]}
    assert by_concept["idea"]["peak_layer"] == 0
    assert "the" in by_concept
    assert "רעיון" in by_concept
    assert by_concept["world"]["prompt_copy"] is True
    assert result["status"] == "calibrated"


def test_uncalibrated_profile_reports_scores_but_abstains():
    result = concept_evidence(
        {0: logits(**{"8": 8}), 1: logits(**{"8": 7})}, [0, 1],
        Tokenizer(), profile(calibrated=False), prompt="", limit=3,
    )
    assert result["status"] == "uncalibrated"
    assert result["abstained"] is True
    assert all(not row["supported"] for row in result["evidence"])


def test_comparison_preserves_absolute_z_scores():
    left = {"evidence": [{"concept": "idea", "peak_null_z": 3.0}]}
    right = {"evidence": [{"concept": "idea", "peak_null_z": 4.5}]}
    row = compare_concept_evidence(left, right)["evidence"][0]
    assert row["null_z_delta"] == 1.5
    assert "confidence" not in row


def test_target_trace_is_diagnostic_and_one_based():
    result = target_trace(
        {0: logits(**{"1": 1, "5": 3}), 1: logits(**{"1": 5, "5": 3})},
        [0, 1], [1, 2], Tokenizer(),
    )
    assert result["layers"][1]["best_rank"] == 1
    assert result["layers"][0]["probability_mass"] > 0
