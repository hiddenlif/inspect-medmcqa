"""MedMCQA Inspect AI evaluation task.

Implements the multi-subject medical multiple-choice benchmark from:
Ankit Pal, Logesh Kumar Umapathi, and Malaikannan Sankarasubbu (2022),
"MedMCQA: A Large-scale Multi-Subject Multi-Choice Dataset for Medical domain
Question Answering", Proceedings of the Conference on Health, Inference, and
Learning (CHIL), arXiv:2203.14371v1.

Dataset source: ``openlifescienceai/medmcqa`` pinned to commit
``91c6572c454088bf71b679ad90aa8dffcd0d5868``. Because the Hugging Face ``test``
split withholds answer keys (``cop == -1``), evaluation defaults to the labeled
``validation`` split (4,183 questions across 21 medical subjects).
"""

from __future__ import annotations

from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import Sample, hf_dataset
from inspect_ai.scorer import choice
from inspect_ai.solver import multiple_choice

DATASET_PATH = "openlifescienceai/medmcqa"
DATASET_REVISION = "91c6572c454088bf71b679ad90aa8dffcd0d5868"

_INDEX_TO_LETTER = ("A", "B", "C", "D")


def record_to_sample(record: dict[str, Any]) -> Sample:
    """Convert one ``openlifescienceai/medmcqa`` row into an Inspect ``Sample``."""
    cop = record["cop"]
    if not isinstance(cop, int) or cop not in (0, 1, 2, 3):
        raise ValueError(
            f"MedMCQA record {record.get('id')!r} has unlabeled or invalid cop={cop!r}. "
            "Use split='validation' or 'train' (the Hugging Face 'test' split withholds labels)."
        )

    choices = [
        str(record["opa"]),
        str(record["opb"]),
        str(record["opc"]),
        str(record["opd"]),
    ]

    return Sample(
        id=str(record["id"]),
        input=str(record["question"]),
        choices=choices,
        target=_INDEX_TO_LETTER[cop],
        metadata={
            "subject_name": record.get("subject_name"),
            "topic_name": record.get("topic_name"),
            "choice_type": record.get("choice_type"),
            "explanation": record.get("exp"),
        },
    )


@task
def medmcqa(
    split: str = "validation",
    subject: str | None = None,
    shuffle: bool = False,
    seed: int = 42,
    cot: bool = False,
) -> Task:
    """MedMCQA biomedical and clinical multiple-choice evaluation (arXiv:2203.14371v1).

    Args:
        split: Dataset split to evaluate. Defaults to ``"validation"`` (4,183 labeled items),
            because ``"test"`` withholds answer labels (``cop == -1``).
        subject: Optional case-insensitive filter on ``subject_name`` (for example,
            ``"Physiology"``, ``"Pathology"``, or ``"Pharmacology"``).
        shuffle: Whether to shuffle dataset order before evaluation.
        seed: Random seed used when ``shuffle=True``.
        cot: Whether to prompt the model to reason step by step before giving its answer letter.
    """
    if split not in ("validation", "train"):
        raise ValueError(
            f"Unsupported split {split!r}; expected 'validation' or 'train' "
            "(the 'test' split has cop == -1 and no public answer key)."
        )

    dataset = hf_dataset(
        path=DATASET_PATH,
        split=split,
        revision=DATASET_REVISION,
        sample_fields=record_to_sample,
        shuffle=shuffle,
        seed=seed,
    )

    if subject is not None:
        target_subject = subject.strip().lower()
        dataset = dataset.filter(
            lambda sample: (
                sample.metadata is not None
                and isinstance(sample.metadata.get("subject_name"), str)
                and sample.metadata["subject_name"].strip().lower() == target_subject
            )
        )

    return Task(
        dataset=dataset,
        solver=multiple_choice(cot=cot),
        scorer=choice(),
    )
