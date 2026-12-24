#!/bin/bash
# bash general/run_general.sh <model> <gpu>: IFEval (chat), MMLU (5-shot), GSM8K (5-shot) for the base model and its self-distilled version.
M=$1; G=$2
cd "$(dirname "$0")/.."; source env.sh; export REMEDY_MODEL=$M CUDA_VISIBLE_DEVICES=$G HF_DATASETS_OFFLINE=1
AD=ckpt/$M
W=${CKPT_DIR:-general/merged}; mkdir -p $W general/out logs
BASE=$(python -c "import common;print(common.qwen3_8b_path())")
[ -s $W/${M}_sft/config.json ] || python general/merge.py $M $AD $W/${M}_sft > logs/general_${M}_merge.log 2>&1
TH=""; case $M in qwen*) TH=",enable_thinking=False";; esac
for V in base sft; do
  P=$BASE; [ $V = sft ] && P=$W/${M}_sft
  MA="pretrained=$P,dtype=bfloat16,gpu_memory_utilization=0.8,max_model_len=4096,seed=0"
  O=general/out/${M}_${V}
  [ -f $O.ifeval.done ] || { lm_eval --model vllm --model_args "$MA$TH" --tasks ifeval --apply_chat_template --batch_size auto --output_path $O/ifeval > logs/general_${M}_${V}_ifeval.log 2>&1 && touch $O.ifeval.done; }
  [ -f $O.mmlu.done ] || { lm_eval --model hf --model_args "pretrained=$P,dtype=bfloat16" --tasks mmlu --num_fewshot 5 --batch_size 16 --device cuda:0 --output_path $O/mmlu > logs/general_${M}_${V}_mmlu.log 2>&1 && touch $O.mmlu.done; }
  [ -f $O.gsm8k.done ] || { lm_eval --model vllm --model_args "$MA" --tasks gsm8k --num_fewshot 5 --batch_size auto --output_path $O/gsm8k > logs/general_${M}_${V}_gsm8k.log 2>&1 && touch $O.gsm8k.done; }
done
ls general/out/${M}_*.done | wc -l | grep -q 6 && rm -rf $W/${M}_sft && echo done $M >> logs/general_done.txt
