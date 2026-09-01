# SPDX-License-Identifier: MIT
"""Fail-closed validation for optional natural-language evidence summaries."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any


SUMMARY_SCHEMA = "summary.v1"
SUMMARY_TEMPLATE = """Summarize only the supported lens evidence below. Treat it as a
calibrated hypothesis, not ground truth. End every sentence in the summary
with one or more citations like [e1-abc123]. Do not invent concepts, layers,
scores, causal conclusions, or confidence values."""
_CITATION = re.compile(r"\[(e-[0-9a-f]{16})\]")
_UNSTRUCTURED_NUMBER = re.compile(r"\bL\d+\b|\b\d+(?:\.\d+)?%")


def compact_summary_input(report: Mapping[str, Any]) -> tuple[list[dict], set[str]]:
    """Expose only prompts and supported evidence to the renderer."""
    if report.get("schema") != "lens_inspection.v2":
        raise ValueError("summarizer requires lens_inspection.v2")
    items, valid_ids = [], set()
    for item in report.get("items", ()):
        by_lens = {}
        for lens, result in item.get("concept_evidence", {}).items():
            supported = []
            for row in result.get("evidence", ()):
                if not row.get("supported"):
                    continue
                valid_ids.add(str(row["evidence_id"]))
                supported.append({key: row[key] for key in (
                    "evidence_id", "concept", "peak_null_z", "peak_layer",
                    "prompt_copy", "episodes",
                )})
            by_lens[str(lens)] = supported
        items.append({"name": item["name"], "prompt": item["prompt"],
                      "evidence": by_lens})
    if not valid_ids:
        raise ValueError("report contains no supported evidence to summarize")
    return items, valid_ids


def validate_summary(document: Mapping[str, Any], valid_ids: set[str]) -> dict[str, Any]:
    """Reject malformed, uncited, or structurally unsupported summaries."""
    if set(document) != {"summary", "cited_evidence_ids", "caveats"}:
        raise ValueError("summary has missing or unexpected fields")
    summary = document["summary"]
    cited_values = document["cited_evidence_ids"]
    caveats = document["caveats"]
    if (not isinstance(summary, str) or not isinstance(cited_values, list)
            or not all(isinstance(value, str) for value in cited_values)
            or not isinstance(caveats, list)
            or not all(isinstance(value, str) for value in caveats)):
        raise ValueError("summary fields have invalid types")
    cited = set(cited_values)
    inline = set(_CITATION.findall(summary))
    if not cited or cited != inline or not cited <= valid_ids:
        raise ValueError("summary contains missing or unsupported evidence citations")
    sentences = [value.strip() for value in re.split(r"(?<=[.!?])\s+", summary)
                 if value.strip()]
    if not sentences or any(not _CITATION.search(sentence) for sentence in sentences):
        raise ValueError("every summary sentence must cite evidence")
    if _UNSTRUCTURED_NUMBER.search(" ".join([summary, *caveats])):
        raise ValueError("summary introduced unstructured layer or confidence claims")
    return {"summary": summary, "cited_evidence_ids": cited_values,
            "caveats": caveats}
