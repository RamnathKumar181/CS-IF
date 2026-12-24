"""Shared utilities for the CS-IF remedy experiments.

Reuses the benchmark's own verifiers (csif_core.py) and mirrors its
evaluation protocol exactly: same system prompt, T=0.7, max 1500 new tokens per
turn, no-thinking mode for Qwen3, the model's own earlier replies stay in context.
"""
import json, random, sys, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import csif_core as core  # noqa: E402

PAIRS = ["hindi_english", "tamil_english", "telugu_english", "malayalam_english",
         "kannada_english", "korean_english", "chinese_english", "french_english",
         "spanish_english", "russian_english"]
SYSTEM_PROMPT = core.SYSTEM_PROMPT
EN_PROMPT_SUFFIX = (" Always write your reply in English, even when the user's message "
                    "mixes in another language.")
QWEN3_8B = None  # resolved lazily


# Base model for every remedy script; set REMEDY_MODEL to run the recipe on another model.
MODELS = {"qwen3-8b": ("Qwen--Qwen3-8B", "<|im_end|>", True, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
          "qwen3-4b": ("Qwen--Qwen3-4B", "<|im_end|>", True, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
          "llama3.1-8b": ("unsloth--Meta-Llama-3.1-8B-Instruct", "<|eot_id|>", False, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
          "phi4-mini": ("microsoft--Phi-4-mini-instruct", "<|end|>", False, ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"])}
MODEL_NAME = os.environ.get("REMEDY_MODEL", "qwen3-8b")
_hub, END_TOKEN, USE_THINK_FLAG, LORA_TARGETS = MODELS[MODEL_NAME]
CHAT_KW = {"enable_thinking": False} if USE_THINK_FLAG else {}


def qwen3_8b_path():
    """Path of the base model selected by REMEDY_MODEL (name kept for the Qwen3-8B runs)."""
    snaps = Path.home() / f".cache/huggingface/hub/models--{_hub}/snapshots"
    return str(next(snaps.iterdir()))


def load_pair(pair):
    cs = json.load(open(ROOT / "dataset" / f"csif_{pair}_cs.json"))
    en = json.load(open(ROOT / "dataset" / f"csif_{pair}_en.json"))
    en_by_id = {x["id"]: x for x in en}
    return [(x, en_by_id[x["id"]]) for x in cs]


def make_split(seed=0, quota=(34, 33, 33), reserve=(10, 10, 10)):
    """Stratified (pair x depth) split. `pool` is ordered; the first `quota` items that
    yield a verified target become the training examples. Pool items not used
    for training stay excluded from the test set, so train and test never overlap."""
    split = {"pool": [], "test": [], "quota": list(quota)}
    for pair in PAIRS:
        items = load_pair(pair)
        for di, depth in enumerate((1, 2, 3)):
            ids = sorted(x["id"] for x, _ in items if x["turn_depth"] == depth)
            rng = random.Random(f"{seed}-{pair}-{depth}")
            rng.shuffle(ids)
            n = quota[di] + reserve[di]
            split["pool"] += ids[:n]
            split["test"] += ids[n:]
    return split


def score(example, replies):
    """replies: list of assistant texts, one per user turn. Returns dict of flags."""
    constraints = core.constraints_for_example(example)
    resp = [(i + 1, r) for i, r in enumerate(replies)]
    full_ok, pure_ok, lang_ok, details = True, True, True, []
    for c in constraints:
        passed, detail = core.check_constraint(c, resp)
        details.append({"type": c["type"], "passed": passed})
        if c["type"] == "output_language":
            if passed is not True:
                full_ok = False
                lang_ok = False
        elif passed is not True:
            full_ok = False
            pure_ok = False
    return {"all_passed": int(full_ok), "pure_passed": int(pure_ok),
            "lang_ok": int(lang_ok), "n_constraints": len(constraints)}


def rollout(llm, examples, n_runs, system_prompt=SYSTEM_PROMPT, max_tokens=1500,
            temperature=0.7, seed=0, lora=None):
    """Multi-turn rollouts. Returns list of (example_idx, run, replies)."""
    from vllm import SamplingParams
    states = [{"ex": i, "run": r, "msgs": [{"role": "system", "content": system_prompt}],
               "replies": []} for i in range(len(examples)) for r in range(n_runs)]
    max_t = max(len(e["turns"]) for e in examples)
    for t in range(max_t):
        act = [s for s in states if t < len(examples[s["ex"]]["turns"])]
        for s in act:
            s["msgs"].append({"role": "user", "content": examples[s["ex"]]["turns"][t]["text"]})
        sps = [SamplingParams(temperature=temperature, max_tokens=max_tokens,
                              seed=hash((seed, s["ex"], s["run"], t)) % (2**31)) for s in act]
        outs = llm.chat([s["msgs"] for s in act], sps, use_tqdm=False,
                        chat_template_kwargs=CHAT_KW, lora_request=lora)
        for s, o in zip(act, outs):
            txt = o.outputs[0].text
            s["msgs"].append({"role": "assistant", "content": txt})
            s["replies"].append(txt)
        print(f"  turn {t+1}: {len(act)} generations", flush=True)
    return [(s["ex"], s["run"], s["replies"]) for s in states]
