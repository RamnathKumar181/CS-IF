"""Evaluate one condition on the held-out test items.

  python eval_model.py --name base_cs     --cond cs
  python eval_model.py --name sft_cs      --cond cs --adapter ckpt/sft_lora
  python eval_model.py --name prompt_cs   --cond cs --system en
Writes results/<name>.csv with per-response rows (full and pure pass flags).
"""
import json, argparse, csv, collections
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--cond", choices=["cs", "en"], required=True)
ap.add_argument("--adapter", default=None)
ap.add_argument("--model", default=None, help="path to merged model; default base Qwen3-8B")
ap.add_argument("--system", choices=["default", "en"], default="default")
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--util", type=float, default=0.62)
ap.add_argument("--pairs", default=None, help="comma-separated subset of pairs")
ap.add_argument("--seed", type=int, default=7)
args = ap.parse_args()

split = json.load(open("data/split.json"))
test_ids = set(split["test"])
pairs = args.pairs.split(",") if args.pairs else PAIRS
items = []
for pair in pairs:
    for cs, en in load_pair(pair):
        if cs["id"] in test_ids:
            items.append(cs if args.cond == "cs" else en)
print(f"{args.name}: {len(items)} held-out items x {args.runs} runs", flush=True)

from vllm import LLM
from vllm.lora.request import LoRARequest
llm = LLM(args.model or qwen3_8b_path(), dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=args.util,
          enforce_eager=True, seed=0, enable_lora=bool(args.adapter), max_lora_rank=64)
lora = LoRARequest("remedy", 1, args.adapter) if args.adapter else None
sysp = SYSTEM_PROMPT + (EN_PROMPT_SUFFIX if args.system == "en" else "")
roll = rollout(llm, items, args.runs, system_prompt=sysp, seed=args.seed, lora=lora)

import os; os.makedirs("results", exist_ok=True)
with open(f"results/{args.name}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["name", "example_id", "lang", "turn_depth", "constraint_class", "cs_mechanism",
                "semantic_tension", "run", "all_passed", "pure_passed", "lang_ok", "final_response"])
    for i, r, reps in roll:
        ex = items[i]; s = score(ex, reps)
        w.writerow([args.name, ex["id"], ex["lang"], ex["turn_depth"], ex.get("constraint_class"),
                    ex.get("cs_mechanism"), ex.get("semantic_tension"), r, s["all_passed"],
                    s["pure_passed"], s["lang_ok"], reps[-1]])
print("done", args.name)
