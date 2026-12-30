# inspect-medmcqa

An [Inspect AI](https://inspect.aisi.org.uk/) evaluation implementing **MedMCQA** from:

> Ankit Pal, Logesh Kumar Umapathi, and Malaikannan Sankarasubbu (2022). *MedMCQA: A Large-scale Multi-Subject Multi-Choice Dataset for Medical domain Question Answering*. Proceedings of the Conference on Health, Inference, and Learning (CHIL), [arXiv:2203.14371v1](https://arxiv.org/abs/2203.14371v1).

## Dataset and scoring

- **Source:** [`openlifescienceai/medmcqa`](https://huggingface.co/datasets/openlifescienceai/medmcqa) pinned to commit `91c6572c454088bf71b679ad90aa8dffcd0d5868` (Apache-2.0).
- **Default split:** `validation` (4,183 four-option multiple-choice questions spanning 21 medical subjects including Physiology, Pathology, Pharmacology, Medicine, Surgery, Anatomy, Biochemistry, and Microbiology). The Hugging Face `test` split withholds ground-truth answer keys (`cop == -1`), so evaluation uses `validation` by default.
- **Solver and scorer:** Uses Inspect's built-in `multiple_choice(cot=...)` solver and `choice()` scorer, reporting `accuracy()` and `stderr()`. Each sample preserves `subject_name`, `topic_name`, `choice_type`, and `explanation` in `sample.metadata`.

## Installation

```bash
uv sync
```

Or install directly from GitHub:

```bash
pip install git+https://github.com/hiddenlif/inspect-medmcqa.git
```

## Running the evaluation

```bash
# Full validation split (4,183 samples)
inspect eval inspect_medmcqa/medmcqa --model openai/gpt-4o-mini

# Filter to one medical subject
inspect eval inspect_medmcqa/medmcqa -T subject=Physiology --model openai/gpt-4o-mini

# Enable chain-of-thought prompting on a quick smoke slice
inspect eval inspect_medmcqa/medmcqa -T cot=true --limit 25 --model mockllm/model
```

## Task parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `split` | `"validation"` | Dataset split (`"validation"` or `"train"`). |
| `subject` | `None` | Optional case-insensitive `subject_name` filter (for example, `"Pathology"`). |
| `shuffle` | `False` | Shuffle sample order before evaluation. |
| `seed` | `42` | Random seed used when `shuffle=True`. |
| `cot` | `False` | Prompt the model to reason step by step before giving its answer letter. |

## Development

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
.venv/bin/ruff check src tests
.venv/bin/mypy src tests
```

## License

MIT
