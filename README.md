# CS-IF

Official code and data for **Drift Is Easy, Parsing Is Hard: Diagnosing and Fixing Instruction Following
Under Code-Switching** by Ramnath Kumar and Cho-Jui Hsieh.

CS-IF tests whether models follow code-checked constraints when a user mixes English with another language.
Every code-switched (CS) conversation has an English twin with the same task and constraints. Scoring each
reply with and without its expected language splits the loss into **drift** (wrong language) and
**parsing failure** (constraint misread).

## Setup

```bash
git clone https://github.com/RamnathKumar181/CS-IF.git && cd CS-IF
conda create -n csif python=3.11 -y && conda activate csif
pip install -r requirements.txt
```

## Layout

- `dataset/`: 5,977 conversations over ten language pairs (`*_cs.json`) and their English twins (`*_en.json`);
  `verified_ids.json` lists the 5,476 pairs of the verified subset
- `csif_core.py`: models, generation, and constraint verifiers
- `evaluate_cs.py`, `evaluate_en.py`, `metrics.py`: run a model and score it
- `remedy/`: self-distillation and the follow-up experiments

## Evaluate

```bash
export OPENAI_API_KEY=...   # API models
# Open-weight models: start a vLLM server and set OLLAMA_BASE_URL=http://localhost:8000/v1

python evaluate_cs.py --dataset dataset/csif_hindi_english_cs.json --models gpt-4o --out results/cs.csv
python evaluate_en.py --dataset dataset/csif_hindi_english_en.json --models gpt-4o --out results/en.csv
python metrics.py --cs results/cs.csv --en results/en.csv
```

## Self-distillation

```bash
pip install -r remedy/requirements.txt
cd remedy
bash run_model.sh qwen3-8b 0          # <qwen3-8b|qwen3-4b|phi4-mini|llama3.1-8b> <gpu>; seed 0 (files named qwen3-8b_*)
bash run_seed.sh 1 0                  # further training seeds: <seed> <gpu> (files named sft_all_s<seed>_*)
bash run_transfer.sh 0                # train on five pairs, test on all ten
for n in 50 100 200 400; do for s in 0 1 2; do bash run_scaling.sh $n $s 0; done; done   # training-set size
python scaling_analysis.py            # share of the gap closed at each size
bash general/run_general.sh qwen3-8b 0   # IFEval, MMLU, GSM8K (after run_model.sh)
```

The training targets and the training/test split ship in `remedy/data/`. Base models must already be in your
HuggingFace cache.

## License

MIT
