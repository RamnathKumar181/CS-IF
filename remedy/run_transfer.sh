#!/bin/bash
# Transfer to unseen pairs: bash run_transfer.sh <gpu>
# Trains Qwen3-8B on Hindi, Tamil, Kannada, Korean, and French only, then evaluates the CS test set of all ten pairs.
# The five unseen pairs are Telugu, Malayalam, Chinese, Spanish, and Russian.
G=$1; T=sft_half
cd "$(dirname "$0")"; source env.sh; export REMEDY_MODEL=qwen3-8b CUDA_VISIBLE_DEVICES=$G
W=${CKPT_DIR:-ckpt/transfer}; mkdir -p "$W" logs results
[ -d "$W/${T}_merged" ] || python train_sft.py --data data/train_targets.json --out "$W/$T" \
  --langs hindi_english,tamil_english,kannada_english,korean_english,french_english > logs/${T}_train.log 2>&1
[ -s results/${T}_cs.csv ] || python eval_model.py --name ${T}_cs --cond cs --model "$W/${T}_merged" --util 0.75 > logs/${T}_cs.log 2>&1
[ -s results/${T}_cs.csv ] && echo "done $T"
