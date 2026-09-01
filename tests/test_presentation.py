# SPDX-License-Identifier: MIT
"""Tests for optional summary disclosure and citation safeguards."""

import pytest

from rlens.presentation import compact_summary_input, validate_summary


def report(*, supported=True):
    return {"schema": "lens_inspection.v2", "items": [{
        "name": "example", "prompt": "private prompt",
        "concept_evidence": {"r-lens": {"evidence": [{
            "evidence_id": "e-0123456789abcdef", "concept": "idea",
            "peak_null_z": 4.0, "peak_layer": 2, "prompt_copy": False,
            "episodes": [], "supported": supported,
        }]}},
    }]}


def test_compaction_discloses_prompt_but_only_supported_evidence():
    compact, valid = compact_summary_input(report())
    assert compact[0]["prompt"] == "private prompt"
    assert valid == {"e-0123456789abcdef"}
    with pytest.raises(ValueError, match="no supported"):
        compact_summary_input(report(supported=False))


def test_summary_requires_inline_known_citations_on_every_sentence():
    valid = {"e-0123456789abcdef"}
    document = {
        "summary": "The lens supports idea as a hypothesis. [e-0123456789abcdef]",
        "cited_evidence_ids": ["e-0123456789abcdef"], "caveats": [],
    }
    # The citation is its own uncited sentence, so fail closed.
    with pytest.raises(ValueError, match="every summary sentence"):
        validate_summary(document, valid)
    document["summary"] = "The lens supports idea as a hypothesis [e-0123456789abcdef]."
    assert validate_summary(document, valid) == document


def test_summary_rejects_unknown_citations_and_numeric_claims():
    valid = {"e-0123456789abcdef"}
    with pytest.raises(ValueError, match="unsupported evidence"):
        validate_summary({
            "summary": "A claim [e-fedcba9876543210].",
            "cited_evidence_ids": ["e-fedcba9876543210"], "caveats": [],
        }, valid)
    with pytest.raises(ValueError, match="unstructured"):
        validate_summary({
            "summary": "It is 95% certain [e-0123456789abcdef].",
            "cited_evidence_ids": ["e-0123456789abcdef"], "caveats": [],
        }, valid)
