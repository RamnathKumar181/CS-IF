#!/bin/bash
# Full remedy pipeline for one model: bash run_model.sh <qwen3-8b|qwen3-4b|phi4-mini|llama3.1-8b> <gpu>
# targets -> SFT (all 10 pairs) -> evals: base_en, base_cs, prompt_cs, sft_cs, sft_en. Outputs are tagged by model.
M=$1; G=$2
cd "$(dirname "$0")"; source env.sh; export REMEDY_MODEL=$M
export CUDA_VISIBLE_DEVICES=$G
mkdir -p logs ckpt data results
TG=data/train_targets_$M.json; [ "$M" = qwen3-8b ] && TG=data/train_targets.json   # shipped targets
[ -s $TG ] || python gen_targets.py --out $TG > logs/${M}_gen.log 2>&1
[ -d ckpt/${M}_merged ] || python train_sft.py --data $TG --out ckpt/$M > logs/${M}_train.log 2>&1
ev() { [ -s results/$1.csv ] || python eval_model.py --name $1 --cond $2 "${@:3}" --util 0.5 > logs/$1.log 2>&1; }
ev ${M}_base_en en
ev ${M}_base_cs cs
ev ${M}_prompt_cs cs --system en
ev ${M}_sft_cs cs --model ckpt/${M}_merged
ev ${M}_sft_en en --model ckpt/${M}_merged
echo done $M > logs/${M}_done.txt
