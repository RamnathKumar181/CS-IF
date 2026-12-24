"""Training-set-size study: share of the English-twin gap closed by self-distillation at each training-set size.

Inputs (all in --results, default results/):
  qwen3-8b_base_en.csv, qwen3-8b_base_cs.csv, qwen3-8b_prompt_cs.csv, qwen3-8b_sft_cs.csv   (bash run_model.sh qwen3-8b <gpu>)
  scale_n{N}_s{seed}_cs.csv                                                                   (bash run_scaling.sh N seed <gpu>)
  sft_all_s{seed}_cs.csv (optional)                                                           (bash run_seed.sh seed <gpu>)
Gap closed = (CSR_new - CSR_CS) / (CSR_EN - CSR_CS) on the shared test conversations, for full CSR and for pure CSR
(parsing gap). The interval is a bootstrap over test conversations of the mean over seeds.
Usage: python scaling_analysis.py [--results results] [--out scaling.json]
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--prefix", default="qwen3-8b_")
ap.add_argument("--out", default="scaling.json")
args = ap.parse_args()
R, P = args.results, args.prefix
EN, CS, PR, FULL0 = (pd.read_csv(f"{R}/{P}{n}.csv") for n in ("base_en", "base_cs", "prompt_cs", "sft_cs"))
# further training seeds of the full set, if run_seed.sh has produced them
FULL_RUNS = [FULL0] + [pd.read_csv(f) for f in sorted(glob.glob(f"{R}/sft_all_s*_cs.csv"))]
FULL = pd.concat(FULL_RUNS, ignore_index=True)


def per_ex(df, col):
    return df.groupby("example_id")[col].mean()


def closed(new, col, ids):
    en, cs, nw = (per_ex(d, col)[ids].values for d in (EN, CS, new))
    return 100 * (nw.mean() - cs.mean()) / (en.mean() - cs.mean())


ids = sorted(set(EN.example_id) & set(CS.example_id) & set(FULL.example_id))
rows = [("0 (CS prompt)", "-", 100 * CS.all_passed.mean(), 0.0, None, 0.0, 100 * CS.lang_ok.mean()),
        ("0 (+ English prompt)", "-", 100 * PR.all_passed.mean(), closed(PR, "all_passed", ids), None,
         closed(PR, "pure_passed", ids), 100 * PR.lang_ok.mean())]
runs = {}
for f in sorted(glob.glob(f"{R}/scale_n*_s*_cs.csv")):
    n, s = map(int, os.path.basename(f)[len("scale_n"):-len("_cs.csv")].split("_s"))
    runs.setdefault(n, []).append(pd.read_csv(f))

rng = np.random.default_rng(0)
out = {}
for n in sorted(runs):
    dfs = runs[n]
    ii = sorted(set(ids).intersection(*[set(d.example_id) for d in dfs]))
    en, cs = per_ex(EN, "all_passed")[ii].values, per_ex(CS, "all_passed")[ii].values
    nw = np.mean([per_ex(d, "all_passed")[ii].values for d in dfs], axis=0)
    idx = rng.integers(0, len(ii), (2000, len(ii)))
    boot = 100 * (nw[idx].mean(1) - cs[idx].mean(1)) / (en[idx].mean(1) - cs[idx].mean(1))
    full = float(np.mean([closed(d, "all_passed", ii) for d in dfs]))
    pure = float(np.mean([closed(d, "pure_passed", ii) for d in dfs]))
    ci = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
    eng = float(np.mean([100 * d.lang_ok.mean() for d in dfs]))
    csr = float(np.mean([100 * d.all_passed.mean() for d in dfs]))
    out[n] = dict(seeds=len(dfs), csr=csr, gap_closed=full, ci=ci, parsing_gap_closed=pure, english_replies=eng)
    rows.append((str(n), len(dfs), csr, full, ci, pure, eng))
rows.append(("765 (all)", len(FULL_RUNS), 100 * FULL.all_passed.mean(), closed(FULL, "all_passed", ids), None,
             closed(FULL, "pure_passed", ids), 100 * FULL.lang_ok.mean()))
rows.append(("English twin", "-", 100 * EN.all_passed.mean(), 100.0, None, 100.0, 100 * EN.lang_ok.mean()))

print(f"{'training conversations':<22} {'seeds':>5} {'CS CSR':>7} {'gap closed':>18} {'parsing gap':>12} {'English':>8}")
for name, k, csr, full, ci, pure, eng in rows:
    g = f"{full:.0f}" + (f" [{ci[0]:.0f}, {ci[1]:.0f}]" if ci else "")
    print(f"{name:<22} {k!s:>5} {csr:7.1f} {g:>18} {pure:12.0f} {eng:8.1f}")
json.dump(out, open(args.out, "w"), indent=1)
