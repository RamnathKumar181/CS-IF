# CS-IF: Instruction Following Under Code-Switching

[![arXiv](https://img.shields.io/badge/arXiv-2612.41238-b31b1b.svg)](https://arxiv.org/abs/2612.41238)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-CS--IF-yellow.svg)](https://huggingface.co/datasets/RamnathKumar181/CS-IF)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official code and data for **[Drift Is Easy, Parsing Is Hard: Diagnosing and Fixing Instruction Following
Under Code-Switching](https://arxiv.org/abs/2612.41238)** by Ramnath Kumar and Cho-Jui Hsieh.

CS-IF tests whether models follow code-checked constraints when a user mixes English with another language.
Every code-switched (CS) conversation has an English (EN) twin with the same task and constraints. Scoring
each reply with and without its expected output language splits the CS-EN gap into two parts:

- **Drift:** the reply is in the wrong language.
- **Parsing failure:** a constraint is misread, whatever language the reply is in.

**Contents:** [Setup](#setup) · [Dataset](#dataset) · [Evaluate](#evaluate) ·
[Self-distillation](#self-distillation) · [Repository layout](#repository-layout) · [Citation](#citation)

## Setup

```bash
git clone https://github.com/RamnathKumar181/CS-IF.git && cd CS-IF
conda create -n csif python=3.11 -y && conda activate csif
pip install -r requirements.txt
```

## Dataset

`dataset/` holds 5,977 CS conversations (`*_cs.json`) and their EN twins (`*_en.json`), with one to three
user turns each. English is paired with ten languages: Chinese, French, Hindi, Kannada, Korean, Malayalam,
Russian, Spanish, Tamil, and Telugu. `verified_ids.json` lists the 5,476 pairs of the verified subset.

Some items were fixed after the original experiments; [`dataset/CHANGES.md`](dataset/CHANGES.md) lists them. To match the
paper, leave out the 83 IDs in `dataset/paper_excluded_ids.json` (`metrics.py --exclude`).

A CS example and its EN twin share an `id`. The main fields are:

| Field | Content |
|---|---|
| `id`, `lang`, `turn_depth` | Example ID, language pair, number of user turns |
| `turns` | User messages, as `{"role", "text"}` |
| `constraints` | Checks run by code, each with a `type`, a `value`, and the turn that introduced it |
| `expected_output_language` | `en`, or `mixed` when the reply language is not checked |
| `constraint_class`, `cs_mechanism`, `semantic_tension` | Labels used for the breakdowns in `metrics.py` |

The constraints cover sentence, paragraph, bullet, and numbered-list counts; banned phrases (anywhere or in
one section); and required phrases at a given position.

### Load from Hugging Face

The same data is on the [Hugging Face Hub](https://huggingface.co/datasets/RamnathKumar181/CS-IF), where you can also
browse it. No clone is needed (`pip install datasets`):

```python
from datasets import load_dataset

ds = load_dataset("RamnathKumar181/CS-IF", split="test")              # all ten pairs
hindi = load_dataset("RamnathKumar181/CS-IF", "hindi", split="test")  # one pair

ex = hindi[0]
ex["turns_cs"], ex["turns_en"], ex["constraints"]   # both prompts and their shared constraints
paper = ds.filter(lambda x: x["in_paper"])          # the 5,894 pairs scored in the paper
```

There, each row holds a CS conversation and its EN twin, and `verified` and `in_paper` replace the two ID files. The
evaluation scripts below read the JSON files in `dataset/`, so clone this repository to run them.

## Evaluate

Each script generates three replies per conversation and scores them with the verifiers in `csif_core.py`.

**API models**

```bash
export OPENAI_API_KEY=...
python evaluate_cs.py --dataset dataset/csif_hindi_english_cs.json --models gpt-4o --out results/cs.csv
python evaluate_en.py --dataset dataset/csif_hindi_english_en.json --models gpt-4o --out results/en.csv
python metrics.py --cs results/cs.csv --en results/en.csv
```

**Open-weight models** are served with [vLLM](https://github.com/vllm-project/vllm), installed separately:

```bash
vllm serve Qwen/Qwen3-8B --port 8000                # in another terminal
export OLLAMA_BASE_URL=http://localhost:8000/v1     # the vLLM endpoint, despite the name
python evaluate_cs.py --dataset dataset/csif_hindi_english_cs.json --models qwen3-8b --out results/cs.csv
```

Model names are the keys of `MODEL_REGISTRY` in `csif_core.py`; add an entry there to evaluate another model.
Set `CSIF_CONCURRENCY` (default 64) to change the number of parallel requests.

**All ten pairs.** Runs append to the output file and skip rows that are already there, so one pair of CSVs
can collect every language and an interrupted run can be restarted:

```bash
for p in chinese french hindi kannada korean malayalam russian spanish tamil telugu; do
  python evaluate_cs.py --dataset dataset/csif_${p}_english_cs.json --models gpt-4o --out results/cs.csv
  python evaluate_en.py --dataset dataset/csif_${p}_english_en.json --models gpt-4o --out results/en.csv
done
```

### Reading the output

`metrics.py` reports these scores for EN and CS, with confidence intervals and paired tests:

| Metric | Meaning |
|---|---|
| CSR | Share of replies that satisfy all constraints |
| SSR | Average share of constraints satisfied per reply |
| CCSR | Share of later turns in multi-turn conversations that satisfy all constraints introduced so far |

It prints the results with the output-language check (Section A) and without it (Section B), then an
attribution table:

| Column | Meaning |
|---|---|
| `Δ_full` | EN minus CS CSR: the total gap |
| `Δ_no_ol` | The same gap without the output-language check: parsing failure |
| `Δ_drift` | `Δ_full − Δ_no_ol`: drift |

To score only the verified subset, filter both CSVs before running `metrics.py`:

```bash
python - <<'EOF'
import json, pandas as pd
ids = set(json.load(open("dataset/verified_ids.json")))
for side in ("cs", "en"):
    df = pd.read_csv(f"results/{side}.csv")
    df[df.example_id.isin(ids)].to_csv(f"results/{side}_verified.csv", index=False)
EOF
python metrics.py --cs results/cs_verified.csv --en results/en_verified.csv
```

## Self-distillation

The remedy fine-tunes a model with LoRA on its own passing replies to the EN twins, used as targets for the
CS prompts. No external model or API is needed. The training targets and the training/test split ship in
`remedy/data/`. Base models must already be in `~/.cache/huggingface/hub`.

```bash
pip install -r remedy/requirements.txt
cd remedy
```

| Experiment | Command |
|---|---|
| Full pipeline, seed 0 (`qwen3-8b`, `qwen3-4b`, `phi4-mini`, or `llama3.1-8b`) | `bash run_model.sh qwen3-8b <gpu>` |
| Further training seeds (Qwen3-8B) | `bash run_seed.sh <seed> <gpu>` |
| Transfer: train on five pairs, test on all ten | `bash run_transfer.sh <gpu>` |
| Training-set size | see below |
| General capability: IFEval, MMLU, GSM8K (after `run_model.sh`) | `bash general/run_general.sh qwen3-8b <gpu>`, then `python general/collect.py` |

```bash
# Training-set size (needs run_model.sh qwen3-8b first)
for n in 50 100 200 400; do for s in 0 1 2; do bash run_scaling.sh $n $s <gpu>; done; done
python scaling_analysis.py    # share of the gap closed at each size
```

Outputs go to `remedy/results/`, logs to `remedy/logs/`, and checkpoints to `remedy/ckpt/` (set `CKPT_DIR` to
move the checkpoints of the seed, transfer, size, and general-capability runs). `remedy/env.sh` holds the
machine-specific settings.

## Repository layout

```
dataset/            CS conversations, EN twins, verified IDs
csif_core.py        model registry, generation, constraint verifiers
evaluate_cs.py      run a model on the CS set
evaluate_en.py      run a model on the EN set
metrics.py          paired CS/EN scores and drift/parsing attribution
remedy/             self-distillation and follow-up experiments
```

## Citation

```bibtex
@misc{kumar2026drifteasyparsinghard,
      title={Drift Is Easy, Parsing Is Hard: Diagnosing and Fixing Instruction Following Under Code-Switching}, 
      author={Ramnath Kumar and Cho-Jui Hsieh},
      year={2026},
      eprint={2612.41238},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.41238}, 
}
```

## License

[MIT](LICENSE)
