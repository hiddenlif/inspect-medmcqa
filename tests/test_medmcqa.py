"""Unit and end-to-end tests for inspect_medmcqa."""

from __future__ import annotations

import importlib.metadata

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai._util.registry import registry_lookup

from inspect_medmcqa import DATASET_PATH, DATASET_REVISION, medmcqa, record_to_sample


def test_record_to_sample_maps_fields_and_target() -> None:
    raw = {
        "id": "sample-1",
        "question": "Which enzyme catalyzes the rate-limiting step of glycolysis?",
        "opa": "Hexokinase",
        "opb": "Phosphofructokinase-1",
        "opc": "Pyruvate kinase",
        "opd": "Aldolase",
        "cop": 1,
        "choice_type": "single",
        "exp": "PFK-1 is the committed rate-limiting step.",
        "subject_name": "Biochemistry",
        "topic_name": "Carbohydrate Metabolism",
    }
    sample = record_to_sample(raw)
    assert sample.id == "sample-1"
    assert sample.target == "B"
    assert sample.choices == [
        "Hexokinase",
        "Phosphofructokinase-1",
        "Pyruvate kinase",
        "Aldolase",
    ]
    assert sample.metadata is not None
    assert sample.metadata["subject_name"] == "Biochemistry"
    assert sample.metadata["topic_name"] == "Carbohydrate Metabolism"


def test_record_to_sample_rejects_unlabeled_test_rows() -> None:
    raw = {
        "id": "test-row-1",
        "question": "Sample question",
        "opa": "A",
        "opb": "B",
        "opc": "C",
        "opd": "D",
        "cop": -1,
        "choice_type": "single",
        "exp": None,
        "subject_name": "Medicine",
        "topic_name": None,
    }
    with pytest.raises(ValueError, match="unlabeled or invalid cop"):
        record_to_sample(raw)


def test_medmcqa_rejects_unlabeled_test_split() -> None:
    with pytest.raises(ValueError, match="Unsupported split"):
        medmcqa(split="test")


def test_entry_point_and_pinned_dataset_constants() -> None:
    assert DATASET_PATH == "openlifescienceai/medmcqa"
    assert len(DATASET_REVISION) == 40
    eps = importlib.metadata.entry_points(group="inspect_ai")
    assert any(ep.name == "inspect_medmcqa" for ep in eps)
    assert registry_lookup("task", "inspect_medmcqa/medmcqa") is not None


def test_medmcqa_loads_pinned_hf_dataset_and_runs_mockllm() -> None:
    task_obj = medmcqa(split="validation", subject="Physiology")
    assert len(task_obj.dataset) > 100
    assert all(
        sample.metadata is not None and sample.metadata["subject_name"] == "Physiology"
        for sample in task_obj.dataset
    )

    logs = inspect_eval(task_obj, model="mockllm/model", limit=5, log_dir=None, display="none")
    assert len(logs) == 1
    assert logs[0].status == "success"
    assert logs[0].results is not None
    assert logs[0].results.total_samples == 5
