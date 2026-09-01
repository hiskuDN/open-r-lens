# SPDX-License-Identifier: MIT
"""Tests for concept-disjoint held-out and causal reliability gates."""

from rlens.calibration import (
    answer_set_margin, answer_vocabulary, bootstrap_median_interval,
    causal_reliability, concept_disjoint_split, crossfit_known_concepts,
    distinguishable_pairs, evidence_records, item_answer_set, normalize_answer_sets,
    select_threshold, threshold_metrics, validate_reliability,
)


def record(item, category, references, predictions):
    return {
        "item_id": item, "category": category,
        "reference_concepts": references,
        "lenses": {"r-lens": [
            {"concept": concept, "peak_null_z": score, "prompt_copy": False}
            for concept, score in predictions
        ]},
    }


def test_evidence_records_preserve_items_without_predictions():
    reports = [{
        "category": "association", "items": [{
            "name": "grief", "reference_concepts": ["Grief"],
            "concept_evidence": {"r-lens": {"evidence": []}},
        }],
    }]
    rows = evidence_records(reports)
    assert rows == [{
        "item_id": "grief", "category": "association",
        "reference_concepts": ["grief"], "lenses": {"r-lens": []},
    }]


def test_split_never_leaks_a_reference_concept():
    rows = [
        record("a", "one", ["shared"], []),
        record("b", "two", ["shared", "bridge"], []),
        record("c", "two", ["bridge"], []),
        record("d", "one", ["unique"], []),
        record("e", "one", ["other"], []),
        record("f", "two", ["last"], []),
    ]
    split = concept_disjoint_split(rows, seed=3)
    owners = {}
    for name, values in split.items():
        for row in values:
            for concept in row["reference_concepts"]:
                assert concept not in owners or owners[concept] == name
                owners[concept] = name


def test_threshold_selection_uses_absolute_precision_and_coverage():
    rows = [
        record("a", "one", ["x"], [("x", 5), ("bad", 1)]),
        record("b", "one", ["y"], [("y", 4), ("bad", 1)]),
        record("c", "two", ["z"], [("z", 3), ("bad", 2)]),
        record("d", "two", ["q"], [("noise", 0)]),
    ]
    selected = select_threshold(rows, "r-lens", minimum_precision=0.8,
                                minimum_coverage=0.5)
    assert selected["status"] == "selected"
    measured = threshold_metrics(rows, "r-lens", selected["threshold_z"])
    assert measured["precision"] >= 0.8
    assert measured["coverage"] >= 0.5


def test_prompt_copies_do_not_count_as_latent_concept_recovery():
    row = record("a", "one", ["x"], [("x", 5)])
    row["lenses"]["r-lens"][0]["prompt_copy"] = True
    measured = threshold_metrics([row], "r-lens", 4)
    assert measured["correct"] == 0


def test_reliability_requires_every_category_to_emit_correct_evidence():
    validation = [
        record("a", "one", ["x"], [("x", 5)]),
        record("b", "two", ["y"], [("y", 5)]),
    ]
    passing = validate_reliability(validation, validation, "r-lens",
                                   minimum_coverage=0.5)
    assert passing["status"] == "passed"
    failing_test = [validation[0], record("b", "two", ["y"], [("bad", 5)])]
    failing = validate_reliability(validation, failing_test, "r-lens",
                                   minimum_coverage=0.5)
    assert failing["status"] == "failed"


def test_bootstrap_and_causal_gate_are_deterministic():
    values = [1.0] * 10
    assert bootstrap_median_interval(values, seed=7, samples=100) == (1.0, 1.0)
    rows = [{"category": "multihop", "candidate_target_loss": 2.0,
             "control_target_loss": 0.5} for _ in range(10)]
    assert causal_reliability(rows, seed=7)["status"] == "passed"
    rows.append({"category": "association", "candidate_target_loss": -100,
                 "control_target_loss": 100})
    assert causal_reliability(rows, seed=7)["status"] == "passed"


def test_answer_sets_canonicalize_aliases_without_losing_display_text():
    normalized = normalize_answer_sets([
        "French",
        [" English ", "Swahili", "english", "Ｓｗａｈｉｌｉ"],
    ])
    assert normalized == [["French"], ["English", "Swahili"]]
    vocabulary = answer_vocabulary(normalized)
    assert vocabulary == {
        "answers": ["French", "English", "Swahili"],
        "accepted_indices": [[0], [1, 2]],
    }


def test_item_answer_set_is_backward_compatible_and_validates_aliases():
    assert item_answer_set({"target": "pound"}) == ["pound"]
    assert item_answer_set({
        "target": "pound", "target_aliases": ["sterling", "Pound"]
    }) == ["pound", "sterling"]
    assert item_answer_set({"prompt": "no behavioral target"}) == []


def test_answer_set_margin_uses_best_valid_against_best_invalid_alias():
    assert answer_set_margin([1.0, 4.0, 3.0], [1, 2]) == 3.0
    assert answer_set_margin([4.0, 1.0, 3.0], [1, 2]) == -1.0


def test_prompt_crossfit_cannot_use_heldout_prompt_to_certify_itself():
    # [prompt][concept][answer]. Prompt 2 is perfect but held out; only prompt
    # 0 supports concept 0, so the evidence majority must reject it.
    scores = [
        [[4.0, 0.0], [0.0, 4.0]],
        [[0.0, 4.0], [4.0, 0.0]],
        [[100.0, -100.0], [-100.0, 100.0]],
    ]
    result = crossfit_known_concepts(
        scores, [[0], [1]], heldout_prompt=2
    )
    assert result["evidence_prompts"] == [0, 1]
    assert result["minimum_prompt_wins"] == 2
    assert result["known_indices"] == []


def test_prompt_crossfit_returns_only_independently_known_concepts():
    scores = [
        [[5.0, 1.0, 0.0], [0.0, 5.0, 1.0], [3.0, 4.0, 2.0]],
        [[4.0, 1.0, 0.0], [0.0, 4.0, 1.0], [3.0, 4.0, 2.0]],
        [[5.0, 1.0, 0.0], [0.0, 5.0, 1.0], [0.0, 1.0, 5.0]],
    ]
    result = crossfit_known_concepts(
        scores, [[0], [1], [2]], heldout_prompt=2
    )
    assert result["known_indices"] == [0, 1]
    assert result["concepts"][2]["prompt_wins"] == 0


def test_distinguishable_pairs_exclude_shared_valid_answers():
    assert distinguishable_pairs([[0], [1, 2], [2, 3]], known_indices=[0, 1, 2]) == [
        [0, 1], [0, 2]
    ]
