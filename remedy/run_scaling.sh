#!/bin/bash
# Training-set-size study (Appendix "Training-set size"): bash run_scaling.sh <N> <seed> <gpu>
# Trains Qwen3-8B with LoRA on data/scale_n<N>_s<seed>.json, evaluates on the CS test set, and deletes the merged
# weights afterwards (about 16 GB each). Run for N in {50,100,200,400} and seed in {0,1,2}, then
# python scaling_analysis.py. Set CKPT_DIR to a disk with enough space (default: ckpt/scale).
N=$1; S=$2; G=$3; T=scale_n${N}_s${S}
cd "$(dirname "$0")"; source env.sh
export REMEDY_MODEL=qwen3-8b CUDA_VISIBLE_DEVICES=$G
W=${CKPT_DIR:-ckpt/scale}; mkdir -p "$W" logs results
if [ ! -s results/${T}_cs.csv ]; then
  [ -d "$W/${T}_merged" ] || python train_sft.py --data data/$T.json --out "$W/$T" > logs/${T}_train.log 2>&1
  python eval_model.py --name ${T}_cs --cond cs --model "$W/${T}_merged" --util 0.75 > logs/${T}_cs.log 2>&1
fi
[ -s results/${T}_cs.csv ] && rm -rf "$W/${T}_merged" && echo "done $T"
