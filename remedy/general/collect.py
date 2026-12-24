"""Collect general-capability results (IFEval prompt-level strict, MMLU 5-shot, GSM8K 5-shot strict) into general.json."""
import glob, json, os
H = os.path.dirname(os.path.abspath(__file__)); out = {}
KEY = {"ifeval": "prompt_level_strict_acc,none", "mmlu": "acc,none", "gsm8k": "exact_match,strict-match"}
for f in sorted(glob.glob(f"{H}/out/*/*/*/results_*.json")):
    run, task = f.split("/out/")[1].split("/")[:2]
    r = json.load(open(f))["results"]
    if task in r and KEY[task] in r[task]:
        out.setdefault(run, {})[task] = 100 * r[task][KEY[task]]
json.dump(out, open(f"{H}/general.json", "w"), indent=1)
for k, v in out.items(): print(f"{k:22s}", {t: round(x, 1) for t, x in v.items()})
