"""
evaluate_cs.py
──────────
Evaluate models on the CODE-SWITCHED dataset.

Usage:
    export OPENAI_API_KEY=sk-...
    python evaluate_cs.py --dataset dataset/csif_hindi_english_cs.json
    python evaluate_cs.py --dataset dataset/csif_hindi_english_cs.json --models gpt-4o gpt-4o-mini
    python evaluate_cs.py --dry-run
"""

import argparse, asyncio, json, os, sys
from collections import Counter
from csif_core import MODELS, MODEL_REGISTRY, RUNS_PER_ITEM, CONCURRENCY, run_eval, smoke_test


def load_dataset(path: str, lang: str | None) -> list:
    with open(path) as f:
        data = json.load(f)
    if lang:
        data = [ex for ex in data if lang.lower() in ex.get("lang", "").lower()]
    return data


def print_stats(dataset: list, label: str) -> None:
    grp_counts  = Counter(ex.get("turn_group",  "?") for ex in dataset)
    td_counts   = Counter(ex.get("turn_depth",  "?") for ex in dataset)
    cc_counts   = Counter(ex.get("constraint_class", "?") for ex in dataset)
    tn_counts   = Counter(ex.get("semantic_tension", "?") for ex in dataset)
    mech_counts = Counter(ex.get("cs_mechanism", "?") for ex in dataset)
    lang_counts = Counter(ex.get("lang", "?") for ex in dataset)

    print(f"\n{'='*65}")
    print(f"Dataset [{label}]: {len(dataset)} examples")
    print("Turn group:", dict(sorted(grp_counts.items())))
    print("Turn depth:", dict(sorted(td_counts.items())))
    print("Constraint class:", dict(cc_counts))
    print("Semantic tension:", dict(tn_counts))
    print("Language:", dict(lang_counts))
    print("CS mechanism (top 6):", dict(mech_counts.most_common(6)))
    total = len(dataset) * len(MODELS) * RUNS_PER_ITEM
    print(f"API calls planned: {total:,}  (~{total/CONCURRENCY*0.8/60:.0f} min @ {CONCURRENCY} concurrent)")
    print(f"{'='*65}\n")


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="./dataset/csif_hindi_english_cs.json")
    p.add_argument("--out",     default="./results/cs_results.csv")
    p.add_argument("--lang",    default=None)
    p.add_argument("--models",  nargs="+")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main():
    args = _parse()
    if args.models:
        bad = [m for m in args.models if m not in MODEL_REGISTRY]
        if bad:
            print(f"Unknown models: {bad}. Available: {list(MODEL_REGISTRY)}")
            sys.exit(1)
        MODELS.clear(); MODELS.extend(args.models)

    needs_openai = any(MODEL_REGISTRY.get(m, {}).get("provider") == "openai" for m in MODELS)
    if not args.dry_run and needs_openai and not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: set OPENAI_API_KEY first (required for OpenAI models).")
        sys.exit(1)

    smoke_test()
    dataset = load_dataset(args.dataset, args.lang)
    if not dataset:
        print("No examples loaded — check --dataset path and --lang filter.")
        sys.exit(1)

    print_stats(dataset, label="CS")
    if args.dry_run:
        print("Dry run — no API calls made.")
        return

    asyncio.run(run_eval(dataset, results_path=args.out, label="CS", models=MODELS))


if __name__ == "__main__":
    main()
