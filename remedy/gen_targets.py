"""Build the 1,000-example training set by rejection sampling from the base model.

For each training example the base model answers the *English twin* (k rollouts);
the first rollout that passes every verifier becomes the target reply for the
code-switched prompt. No external model or API is used. Also stores, for DPO,
a failing base rollout on the code-switched prompt when one exists.
"""
import json, sys, argparse, collections
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--out", default="data/train_targets.json")
args = ap.parse_args()

split = make_split()
json.dump(split, open("data/split.json", "w"))
by_id = {}
for pair in PAIRS:
    for cs, en in load_pair(pair):
        by_id[cs["id"]] = (cs, en)
pool = split["pool"]
en_ex = [by_id[i][1] for i in pool]
cs_ex = [by_id[i][0] for i in pool]

from vllm import LLM
llm = LLM(qwen3_8b_path(), dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=float(sys.argv[-1]) if False else 0.62,
          enforce_eager=True, seed=0)
print("EN-twin rollouts", flush=True)
en_roll = rollout(llm, en_ex, args.k, seed=1)
print("CS rollouts (for DPO negatives)", flush=True)
cs_roll = rollout(llm, cs_ex, 2, seed=2)

en_pass = collections.defaultdict(list)
for i, r, reps in en_roll:
    if score(en_ex[i], reps)["all_passed"]:
        en_pass[i].append(reps)
cs_fail = collections.defaultdict(list)
for i, r, reps in cs_roll:
    if not score(cs_ex[i], reps)["all_passed"]:
        cs_fail[i].append(reps)

quota = dict(zip((1, 2, 3), split["quota"]))
kept, got = [], collections.Counter()
drop = collections.Counter()
for i, ex_id in enumerate(pool):
    cs, en = by_id[ex_id]
    key = (cs["lang"], cs["turn_depth"])
    if got[key] >= quota[cs["turn_depth"]]:
        continue
    if not en_pass[i]:
        drop[key] += 1
        continue
    got[key] += 1
    kept.append({"id": ex_id, "lang": cs["lang"], "turn_depth": cs["turn_depth"],
                 "user_turns": [t["text"] for t in cs["turns"]],
                 "chosen": en_pass[i][0],
                 "rejected": cs_fail[i][0] if cs_fail[i] else None})
json.dump(kept, open(args.out, "w"), ensure_ascii=False)
print("kept", len(kept), "dropped (no passing EN rollout)", sum(drop.values()),
      "with DPO negative", sum(1 for k in kept if k["rejected"]))
print({k: v for k, v in sorted(got.items())})
