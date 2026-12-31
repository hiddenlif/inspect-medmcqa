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

## Baseline results (full `validation` split, `N = 4,183`)

Evaluated on `2026-12-30` with default settings (`split="validation"`, `cot=False`) and zero HTTP retries:

| Model | Correct / Total | Accuracy | Stderr |
| --- | ---: | ---: | ---: |
| `anthropic/claude-haiku-5-5` | 3,295 / 4,183 | 78.77% | 0.63% |
| `openai/gpt-5.5-2026-04-23` | 3,649 / 4,183 | 87.23% | 0.52% |

Paired comparison via [`inspect-judge-calibration`](https://pypi.org/project/inspect-judge-calibration/) (`compare_eval_logs` across all 4,183 matched items): `GPT-5.5` outperformed `Claude Haiku 5.5` by `+8.46 pp` (`489` vs. `135` discordant items; exact two-sided McNemar `p = 5.18e-48`). Clustering by `subject_name` (21 groups) widened the standard error 3.4x from `0.58 pp` (item-level 95% CI `[+7.32, +9.61] pp`) to `2.00 pp` (subject-clustered 95% CI `[+4.29, +12.64] pp`), driven heavily by `Dental` (`n = 1,318`, `31.5%` of the split, `+14.3 pp`, Holm-Bonferroni `p_adj = 1.08e-28`). Six of 21 subjects remained significant after Holm-Bonferroni correction at `alpha = 0.05` (`Dental`, `Biochemistry`, `Surgery`, `Gynaecology & Obstetrics`, `Anatomy`, and `Medicine`).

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
