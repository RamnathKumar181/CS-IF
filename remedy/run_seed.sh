#!/bin/bash
# bash run_seed.sh <seed> <gpu>: retrain the full Qwen3-8B remedy (all 765 targets) with another training seed; eval CS and EN.
S=$1; G=$2; T=sft_all_s${S}
cd "$(dirname "$0")"; source env.sh; export REMEDY_MODEL=qwen3-8b CUDA_VISIBLE_DEVICES=$G
W=${CKPT_DIR:-ckpt/seeds}; mkdir -p $W logs ckpt results
[ -d $W/${T}_merged ] || python train_sft.py --data data/train_targets.json --out $W/$T --seed $S > logs/${T}_train.log 2>&1
mkdir -p ckpt/$T && cp $W/$T/adapter_* ckpt/$T/
[ -s results/${T}_cs.csv ] || python eval_model.py --name ${T}_cs --cond cs --model $W/${T}_merged --util 0.75 > logs/${T}_cs.log 2>&1
[ -s results/${T}_en.csv ] || python eval_model.py --name ${T}_en --cond en --model $W/${T}_merged --util 0.75 > logs/${T}_en.log 2>&1
[ -s results/${T}_cs.csv ] && [ -s results/${T}_en.csv ] && rm -rf $W/${T}_merged $W/$T && echo done $T >> logs/seed_done.txt
