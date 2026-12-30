"""Inspect AI evaluation implementing MedMCQA (Pal et al., 2022, arXiv:2203.14371v1)."""

from inspect_medmcqa.medmcqa import DATASET_PATH, DATASET_REVISION, medmcqa, record_to_sample

__version__ = "0.1.0"

__all__ = [
    "DATASET_PATH",
    "DATASET_REVISION",
    "__version__",
    "medmcqa",
    "record_to_sample",
]
