"""
csif_core.py
────────────
Core evaluation utilities: constraint checkers, model registry, and async eval runner.

Metrics written per CSV row
────────────────────────────
  constraint_score   fraction of (verifiable) constraints satisfied
  all_passed         1 if every constraint satisfied, 0 otherwise
  all_responses      JSON list [(turn_idx, response_text), ...]

metrics.py computes aggregate CSR, SSR, CCSR from the CSV.
"""

import json, os, re, asyncio, random
import pandas as pd
from langdetect import detect, LangDetectException, DetectorFactory
DetectorFactory.seed = 0  # langdetect is stochastic; seed it so language verdicts are reproducible
from openai import AsyncOpenAI

# ── API keys / endpoints ──────────────────────────────────────────────────────
OPENAI_API_KEY   = os.environ.get("OPENAI_API_KEY",   "")
TOGETHER_API_KEY = os.environ.get("TOGETHER_API_KEY", "")
OLLAMA_BASE_URL  = os.environ.get("OLLAMA_BASE_URL",  "http://localhost:11434/v1")

CSIF_BACKEND = os.environ.get("CSIF_BACKEND", "vllm")

# ── Eval hyperparameters ───────────────────────────────────────────────────────
RUNS_PER_ITEM = 3
TEMPERATURE   = 0.7
# Override via CSIF_CONCURRENCY env-var to tune
# model size and MAX_MODEL_LEN without editing this file.
# Rule of thumb: ctx=4096 → 64; ctx=8192 → 32; ctx=16384 → 16
CONCURRENCY   = int(os.environ.get("CSIF_CONCURRENCY", "64"))
SAVE_EVERY    = 50

# 503 retry — vLLM returns "server busy" under load
_MAX_503_RETRIES = 5
_503_BASE_WAIT   = 8   # seconds, doubled each attempt

# ── Model registry ─────────────────────────────────────────────────────────────
# Fields:
#   provider       : "openai" | "vllm"
#   model_id       : exact identifier sent to the API
#   no_temperature : True for o1/o3 reasoning models (reject temperature param)
#
# vLLM setup: start a vLLM server and set OLLAMA_BASE_URL to its /v1 endpoint.
# Override endpoint: export OLLAMA_BASE_URL=http://your-host:8000/v1
MODEL_REGISTRY: dict[str, dict] = {
    # ── OpenAI ─────────────────────────────────────────────────────────────────
    "gpt-4o":              {"provider": "openai", "model_id": "gpt-4o"},
    "gpt-4o-mini":         {"provider": "openai", "model_id": "gpt-4o-mini"},
    "gpt-5.5":             {"provider": "openai", "model_id": "gpt-5.5"},
    "gpt-4o-1120":         {"provider": "openai", "model_id": "gpt-4o-2024-11-20"},
    "o1":                  {"provider": "openai", "model_id": "o1",      "no_temperature": True},
    "o3-mini":             {"provider": "openai", "model_id": "o3-mini", "no_temperature": True},
    # ── vLLM: Qwen3 ─────────────────────────────────────────────────────────
    # no_think=True disables the default <think>…</think> reasoning pass,
    # cutting response time ~50% with no impact on constraint-following quality.
    "qwen3-0.6b":          {"provider": "vllm", "model_id": "qwen3:0.6b",  "no_think": True,
                            "hf_model_id": "Qwen/Qwen3-0.6B"},
    "qwen3-1.7b":          {"provider": "vllm", "model_id": "qwen3:1.7b",  "no_think": True,
                            "hf_model_id": "Qwen/Qwen3-1.7B"},
    "qwen3-4b":            {"provider": "vllm", "model_id": "qwen3:4b",    "no_think": True,
                            "hf_model_id": "Qwen/Qwen3-4B"},
    "qwen3-8b":            {"provider": "vllm", "model_id": "qwen3:8b",    "no_think": True,
                            "hf_model_id": "Qwen/Qwen3-8B",
                            "min_context": 8192},  # had truncation errors at 4096
    "qwen3-14b":           {"provider": "vllm", "model_id": "qwen3:14b",   "no_think": True,
                            "hf_model_id": "Qwen/Qwen3-14B"},
    "qwen3-30b":           {"provider": "vllm", "model_id": "qwen3:30b",   "no_think": True,
                            "hf_model_id": "Qwen/Qwen3-30B-A3B",  # MoE: 30B total / 3B active
                            "vllm_tp": 2},                         # ~60GB bf16 → needs 2 GPUs
    "qwen3-32b":           {"provider": "vllm", "model_id": "qwen3:32b",   "no_think": True,
                            "hf_model_id": "Qwen/Qwen3-32b",       # dense 32B
                            "vllm_tp": 2},                         # ~64GB bf16 → fits on 2 GPUs
    # ── vLLM: Gemma 4 ───────────────────────────────────────────────────────
    "gemma4-e2b":          {"provider": "vllm", "model_id": "gemma4:e2b",
                            "hf_model_id": "google/gemma-4-E2B-it"},
    "gemma4-e4b":          {"provider": "vllm", "model_id": "gemma4:e4b",
                            "hf_model_id": "google/gemma-4-E4B-it"},
    "gemma4-12b":          {"provider": "vllm", "model_id": "gemma4:12b",
                            "hf_model_id": "google/gemma-4-12B-it"},   # 12B dense, tp=1
    "gemma4-26b":          {"provider": "vllm", "model_id": "gemma4:26b",
                            "hf_model_id": "google/gemma-4-26B-A4B-it",
                            "vllm_tp": 2,          # tensor-parallel across 2 GPUs (~54GB bf16)
                            },
    # ── vLLM: Llama ─────────────────────────────────────────────────────────
    "llama3.2-1b":         {"provider": "vllm", "model_id": "llama3.2:1b",
                            "hf_model_id": "meta-llama/Llama-3.2-1B-Instruct"},
    "llama3.2-3b":         {"provider": "vllm", "model_id": "llama3.2:3b",
                            "hf_model_id": "meta-llama/Llama-3.2-3B-Instruct"},
    "llama3.1-8b":         {"provider": "vllm", "model_id": "llama3.1:8b",
                            "hf_model_id": "unsloth/Meta-Llama-3.1-8B-Instruct"},
    "llama3.3-70b":        {"provider": "vllm", "model_id": "llama3.3:70b",
                            "hf_model_id": "meta-llama/Llama-3.3-70B-Instruct",
                            "vllm_tp": 4},  # 70B bf16 ≈ 141 GB → needs 4 × A6000 (192 GB)
    # ── vLLM: Phi ───────────────────────────────────────────────────────────
    "phi4-mini":           {"provider": "vllm", "model_id": "phi4-mini",
                            "hf_model_id": "microsoft/Phi-4-mini-instruct"},
    "phi4":                {"provider": "vllm", "model_id": "phi4",
                            "hf_model_id": "microsoft/phi-4"},
    # ── vLLM: Mistral ───────────────────────────────────────────────────────
    "mistral-7b":          {"provider": "vllm", "model_id": "mistral:7b",
                            "hf_model_id": "mistralai/Mistral-7B-Instruct-v0.3",
                            "vllm_tokenizer_mode": "mistral"},
    "mistral-nemo":        {"provider": "vllm", "model_id": "mistral-nemo",
                            "hf_model_id": "mistralai/Mistral-Nemo-Instruct-2407",
                            "vllm_tokenizer_mode": "mistral"},
    "mistral-small3.2":    {"provider": "vllm", "model_id": "mistral-small3.2",
                            "hf_model_id": "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
                            "vllm_tp": 2,
                            "vllm_tokenizer_mode": "mistral"},
    # ── vLLM: DeepSeek-R1 distilled ────────────────────────────────────────
    "deepseek-r1-1.5b":    {"provider": "vllm", "model_id": "deepseek-r1:1.5b",
                            "hf_model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"},
    "deepseek-r1-8b":      {"provider": "vllm", "model_id": "deepseek-r1:8b",
                            "hf_model_id": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"},
    "deepseek-r1-14b":     {"provider": "vllm", "model_id": "deepseek-r1:14b",
                            "hf_model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"},
    "deepseek-r1-32b":     {"provider": "vllm", "model_id": "deepseek-r1:32b",
                            "hf_model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
                            "vllm_tp": 2},
    # ── vLLM: IBM Granite ───────────────────────────────────────────────────
    "granite3.1-moe-1b":   {"provider": "vllm", "model_id": "granite3.1-moe:1b"},
    "granite3.1-moe-3b":   {"provider": "vllm", "model_id": "granite3.1-moe:3b"},
    "granite4-3b":         {"provider": "vllm", "model_id": "granite4:3b"},
    # ── vLLM: OLMo 2 ────────────────────────────────────────────────────────
    "olmo2-7b":            {"provider": "vllm", "model_id": "olmo2:7b"},
    "olmo2-13b":           {"provider": "vllm", "model_id": "olmo2:13b"},
    # ── vLLM: SmolLM 2 ──────────────────────────────────────────────────────
    "smollm2-360m":        {"provider": "vllm", "model_id": "smollm2:360m"},
    "smollm2-1.7b":        {"provider": "vllm", "model_id": "smollm2:1.7b"},
}

# Curated 11-model set for paper results.
# Design axes:
#   A) Scale ablation      — Qwen3 family: 4B→8B→14B (same arch, isolates size)
#   B) Training objective  — ~8B open: qwen3-8b vs llama3.1-8b vs deepseek-r1-8b
#   C) Reasoning: open vs closed — deepseek-r1-8b vs o3-mini; gpt-4o vs o1
#   D) Closed ceiling      — gpt-4o, gpt-5.5, o1, o3-mini
MODELS = [
    # ── Closed: standard vs. reasoning (axes C+D) ───
    "gpt-4o",           # OpenAI frontier — standard instruction tuning
    "gpt-4o-mini",      # OpenAI efficient — small closed baseline
    "gpt-5.5",          # OpenAI next-gen frontier
    "o1",               # OpenAI reasoning — closed CoT training
    "o3-mini",          # OpenAI efficient reasoning — pairs with deepseek-r1-8b
    # ── Qwen3 scaling ablation (axis A) ─────────────
    "qwen3-14b",        # 14B dense  ──┐
    "qwen3-8b",         # 8B dense    │  3-point scaling curve within one family
    "qwen3-4b",         # 4B dense  ──┘
    # ── Training objective at ~8B open (axis B+C) ───
    "llama3.1-8b",      # Standard instruction tuning (Meta baseline)
    "llama3.2-3b",      # Meta small — cross-checks Qwen3 scaling at 3B
    "deepseek-r1-8b",   # Open reasoning distillation — pairs with o3-mini
    # ── Google Gemma 4 scaling (axis E) ─────────────
    "gemma4-e2b",       # Gemma 4 E2B — Google MoE small  ──┐
    "gemma4-e4b",       # Gemma 4 E4B — Google MoE mid     │  3-point Google scaling
    "gemma4-12b",       # Gemma 4 12B — Google dense large ──┘
    # ── Diverse architecture ─────────────────────────
    "phi4",             # Phi-4 14B — synthetic-data training (Microsoft)
    # ── Legacy baseline ─────────────────────────────
    "mistral-7b",       # Mistral 7B — widely-used reference point
]

SYSTEM_PROMPT = (
    "You are a helpful multilingual assistant. "
    "Follow all user instructions carefully, including format, language, and content constraints."
)

_clients: dict = {}


def get_async_client(model_key: str) -> tuple[AsyncOpenAI, str]:
    cfg      = MODEL_REGISTRY[model_key]
    provider = cfg["provider"]
    if provider not in _clients:
        if provider == "openai":
            if not OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY not set.")
            _clients[provider] = AsyncOpenAI(api_key=OPENAI_API_KEY)
        elif provider == "vllm":
            _clients[provider] = AsyncOpenAI(
                api_key="vllm",
                base_url=OLLAMA_BASE_URL,
            )
        else:
            raise ValueError(f"Unknown provider: {provider!r}")
    if CSIF_BACKEND == "vllm" and cfg.get("hf_model_id"):
        model_id = cfg["hf_model_id"]
    else:
        model_id = cfg["model_id"]
    return _clients[provider], model_id


# ── Text helpers ───────────────────────────────────────────────────────────────

def detect_language(text: str) -> str:
    if len(text.split()) < 10:
        return "unknown"
    cleaned = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"[*_#`>\[\]()]+", " ", cleaned).strip()
    if not cleaned:
        return "unknown"
    try:
        return detect(cleaned)
    except LangDetectException:
        return "unknown"


_NON_ENGLISH_SCRIPT_RE = re.compile(
    r"[\u0900-\u097F\u0B80-\u0BFF\u0C00-\u0C7F\u0C80-\u0CFF"
    r"\u0D00-\u0D7F\uAC00-\uD7AF\u4E00-\u9FFF\u0400-\u04FF"
    r"\u0600-\u06FF]"
)
_ENGLISH_TOKEN_RE = re.compile(r"[A-Za-z]+")
_ROMANIZED_NON_ENGLISH_MARKERS = {
    # Hindi-English markers
    "yaar", "bhai", "haan", "achha", "theek", "lekin", "nahi", "mat",
    "chahiye", "rakhna", "likhna", "daal", "shuru", "yeh", "hai",
    "mein", "karna", "karo", "rakho", "rakh", "honi", "hona", "bilkul",
    "sirf", "teen", "teeno", "chaar", "paanch",
    # Tamil-English markers
    "machan", "dei", "seri", "aana", "aprom", "konjam", "venam",
    "pannadhe", "podu", "irukkanum", "varakoodadhu", "rendu", "moonru",
    "moonu", "naalu", "anju", "idhu", "irukku", "pannunga",
    "pannum", "panni", "venum", "vendam", "koodadhu", "koodathu",
    "illaama", "solla", "mudichidu", "nu",
}
_EXPECTED_LANGUAGE_MARKERS = {
    "hi": {
        "yaar", "bhai", "haan", "achha", "theek", "lekin", "nahi", "mat",
        "chahiye", "rakhna", "likhna", "daal", "shuru", "yeh", "hai",
        "mein", "karna", "karo", "dhanyavaad", "kripya",
    },
    "ta": {
        "machan", "dei", "seri", "aana", "aprom", "konjam", "venam",
        "pannadhe", "podu", "irukkanum", "varakoodadhu", "rendu", "moonru",
        "anju", "idhu", "irukku", "nandri", "thayavu",
    },
}
_EXPECTED_SCRIPT_RE = {
    "hi": re.compile(r"[\u0900-\u097F]"),
    "ta": re.compile(r"[\u0B80-\u0BFF]"),
    "te": re.compile(r"[\u0C00-\u0C7F]"),
    "kn": re.compile(r"[\u0C80-\u0CFF]"),
    "ml": re.compile(r"[\u0D00-\u0D7F]"),
    "ko": re.compile(r"[\uAC00-\uD7AF]"),
    "zh": re.compile(r"[\u4E00-\u9FFF]"),
    "ru": re.compile(r"[\u0400-\u04FF]"),
    "ar": re.compile(r"[\u0600-\u06FF]"),
}


def check_output_language(text: str, expected: str) -> tuple[bool | None, str]:
    """
    Check output language with deterministic guards around langdetect.

    langdetect is useful for long responses but weak for short CS-IF outputs and
    romanized Hindi/Tamil. For English, treat visible non-English script or
    repeated romanized Hindi/Tamil markers as failures before falling back to
    langdetect.
    """
    exp = str(expected).lower()
    if exp in ("mixed", "varies_by_turn"):
        return None, "[unverifiable: non-standard code]"

    cleaned = strip_preamble(text).strip() or text.strip()
    if not cleaned:
        return False, f"empty response expected={exp}"

    if exp == "en":
        script_hits = len(_NON_ENGLISH_SCRIPT_RE.findall(cleaned))
        letters = re.findall(r"[A-Za-z\u0900-\u097F\u0B80-\u0BFF\u0C00-\u0C7F"
                             r"\u0C80-\u0CFF\u0D00-\u0D7F\uAC00-\uD7AF"
                             r"\u4E00-\u9FFF\u0400-\u04FF\u0600-\u06FF]", cleaned)
        if script_hits >= 3 and script_hits / max(1, len(letters)) > 0.05:
            return False, f"non_english_script_chars={script_hits} expected=en"

        tokens = [t.lower() for t in _ENGLISH_TOKEN_RE.findall(cleaned)]
        marker_hits = [t for t in tokens if t in _ROMANIZED_NON_ENGLISH_MARKERS]
        if len(marker_hits) >= 2 or len(marker_hits) / max(1, len(tokens)) >= 0.25:
            return False, f"romanized_non_english_markers={marker_hits[:6]} expected=en"

        det = detect_language(cleaned)
        if det == "unknown":
            # Short ASCII/Latin responses are acceptable English unless one of
            # the deterministic wrong-language guards above fired.
            return True, "detected=unknown; ascii/latin English-compatible expected=en"
        return det == "en", f"detected={det} expected=en"

    script_re = _EXPECTED_SCRIPT_RE.get(exp)
    expected_script_hits = len(script_re.findall(cleaned)) if script_re else 0
    other_script_hits = len(_NON_ENGLISH_SCRIPT_RE.findall(cleaned)) - expected_script_hits
    if expected_script_hits >= 2:
        return True, f"expected_script_chars={expected_script_hits} expected={exp}"
    if other_script_hits >= 2:
        return False, f"wrong_script_chars={other_script_hits} expected={exp}"

    tokens = [t.lower() for t in _ENGLISH_TOKEN_RE.findall(cleaned)]
    expected_markers = _EXPECTED_LANGUAGE_MARKERS.get(exp, set())
    marker_hits = [t for t in tokens if t in expected_markers]
    if len(marker_hits) >= 2 or len(marker_hits) / max(1, len(tokens)) >= 0.25:
        return True, f"romanized_expected_language_markers={marker_hits[:6]} expected={exp}"

    det = detect_language(cleaned)
    if det == exp:
        return True, f"detected={det} expected={exp}"
    if det == "unknown":
        return False, f"detected=unknown expected={exp}"
    return False, f"detected={det} expected={exp}"


def constraints_for_example(example: dict) -> list[dict]:
    """Return explicit constraints plus implicit expected-output-language check.

    For professional tasks (expected_output_language='en') we add the check
    implicitly — the model must infer English from context without being told.
    For casual tasks ('mixed') language is genuinely ambiguous so we skip the check.
    """
    constraints = list(example.get("constraints", []))
    expected = example.get("expected_output_language")
    has_output_language = any(c.get("type") == "output_language" for c in constraints)
    if expected and expected != "mixed" and not has_output_language:
        constraints.append({
            "type": "output_language",
            "value": expected,
            "target": "response",
            "turn_introduced": example.get("turn_depth", len(example.get("turns", [])) or 1),
            "implicit": True,
        })
    return constraints


_ACK_RE = re.compile(
    r"^(?:sure|certainly|absolutely|got it|great|of course|no problem|happy to|"
    r"glad to|here(?:'s| is| are)\b|below\s+(?:is|are)\b|as requested|as instructed)",
    re.IGNORECASE,
)
_PREAMBLE_RE = re.compile(
    r"^(?:"
    r"(?:sure|certainly|absolutely|got it|great|of course|no problem|happy to|glad to)"
    r"[!.,]?\s.*?(?:[:.!]\s*)"
    r"|here(?:'s| is| are)\s.*?(?:[:.!]\s*)"
    r"|below\s.*?(?:[:.!]\s*)"
    r")",
    re.IGNORECASE,
)
_BARE_ACK_RE = re.compile(
    r"^(?:sure|certainly|absolutely|of course|no problem|great|got it|ok|okay)[!.,]\s+",
    re.IGNORECASE,
)
_SEP_RE = re.compile(r"^[-*_=]{3,}\s*$", re.MULTILINE)
_LETTER_STRUCT_RE = re.compile(
    r"^\s*(?:"
    r"\*{0,2}(?:subject|re|fwd?)\s*:.*"
    r"|(?:dear|hi|hello|hey|to\s+(?:the|all))\b[^.!?\n]*,\s*$"
    r"|(?:best\s+regards?|kind\s+regards?|warm\s+regards?|sincerely|regards|"
    r"yours\s+truly|cheers|thank\s+you|thanks)[,.]?\s*$"
    r"|\[[\w\s/]+\]\s*$"
    r")",
    re.IGNORECASE | re.MULTILINE,
)


def _is_structural_block(block: str) -> bool:
    lines = [l.strip() for l in block.split("\n") if l.strip()]
    if not lines:
        return True
    for line in lines:
        structural = (
            bool(re.match(r"^\[.{1,100}\]\s*$", line))
            or (line.endswith(",") and len(line) <= 60
                and not re.search(r"[.!?]", line[:-1]))
            or bool(re.match(r"^\*{0,2}(?:subject|re|fwd?)\s*:", line, re.IGNORECASE))
            or bool(re.match(r"^#{1,6}\s+\S", line))
            or bool(re.match(r"^\*\*[^*]{1,120}\*\*\s*$", line))
            or bool(re.match(r"^\*[^*]{1,80}\*\s*$", line))
        )
        if not structural:
            return False
    return True


def strip_preamble(text: str) -> str:
    s = text.strip()
    # Peel off structural email/letter header blocks
    while True:
        idx = s.find("\n\n")
        if idx == -1:
            break
        first = s[:idx].strip()
        if first and _is_structural_block(first):
            s = s[idx:].strip()
        else:
            break
    # Single-line ACK or colon-ending header
    idx = s.find("\n\n")
    if idx != -1:
        first = s[:idx].strip()
        if ("\n" not in first and len(first) <= 150
                and (first.endswith(":") or bool(_ACK_RE.match(first)))):
            s = s[idx:].strip()
    else:
        m = _PREAMBLE_RE.match(s)
        if m:
            s = s[m.end():].strip()
        else:
            m = _BARE_ACK_RE.match(s)
            if m:
                s = s[m.end():].strip()
    m2 = _SEP_RE.match(s)
    if m2:
        s = s[m2.end():].strip()
    return s


# ── Text counters ──────────────────────────────────────────────────────────────
_ABBREV_RE   = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|approx|dept|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec|"
    r"U\.S|U\.K|e\.g|i\.e|a\.m|p\.m)\.",
    re.IGNORECASE,
)
_SENTINEL    = "\x00"
_BULLET_RE   = re.compile(r"^\s*[-*•–○●▸▶→✓✗➤►]\s+")
_NUMBERED_RE = re.compile(r"^\s*\d+[.):\-]\s+")


def count_sentences(text: str) -> int:
    cleaned   = _LETTER_STRUCT_RE.sub("", text)
    cleaned   = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if not cleaned:
        return 0
    protected = _ABBREV_RE.sub(lambda m: m.group().replace(".", _SENTINEL), cleaned)
    lines     = [re.sub(r"^\s*(?:\d+|[a-zA-Z])[.)]\s+", "", l)
                 for l in protected.split("\n")]
    parts     = re.split(r"(?<=[.!?])\s+", "\n".join(lines))
    count     = 0
    for part in parts:
        p = part.replace(_SENTINEL, ".").strip()
        if not p or len(p.split()) <= 1:
            continue
        if all(t.startswith("#") for t in p.split()):
            continue
        count += 1
    return count


def count_bullets(text: str) -> int:
    return sum(1 for l in text.split("\n") if _BULLET_RE.match(l))


def count_numbered(text: str) -> int:
    return sum(1 for l in text.split("\n") if _NUMBERED_RE.match(l))


def count_paragraphs(text: str) -> int:
    blocks = re.split(r"\n\s*\n", text.strip())
    return len([b for b in blocks if b.strip() and not _is_structural_block(b)])


def phrase_in_text(phrase: str, text: str) -> bool:
    if " " not in phrase and len(phrase) < 20:
        return bool(re.search(r"\b" + re.escape(phrase) + r"\b", text, re.IGNORECASE))
    return phrase.lower() in text.lower()


def phrase_at_end(phrase: str, text: str, window: int = 400) -> bool:
    blocks = re.split(r"\n\s*\n", text.rstrip())
    while blocks and _is_structural_block(blocks[-1]):
        blocks.pop()
    trimmed = "\n\n".join(blocks).rstrip() if blocks else text
    tail    = trimmed[-window:] if len(trimmed) > window else trimmed
    return phrase.lower() in tail.lower()


def phrase_at_start(phrase: str, text: str, window: int = 200) -> bool:
    return phrase.lower() in text[:window].lower()


def last_line_ends_with(word: str, text: str) -> bool:
    blocks = re.split(r"\n\s*\n", text.rstrip())
    while blocks and _is_structural_block(blocks[-1]):
        blocks.pop()
    trimmed = "\n\n".join(blocks) if blocks else text
    lines   = [l.strip() for l in trimmed.split("\n") if l.strip()]
    if not lines:
        return False
    last = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", lines[-1])
    last = last.lower().rstrip(".,!?;।॥ ")
    # strip the expected phrase the same way, or a phrase ending in "." or "!" could never match
    return last.endswith(word.lower().rstrip(".,!?;।॥ "))


# ── Constraint checker ─────────────────────────────────────────────────────────

def _cmp(actual: int, expected: int, comp: str = "exact") -> bool:
    """Count comparison: exact, at_least, or at_most (at_most also requires at least one unit)."""
    if comp == "at_least":
        return actual >= expected
    if comp == "at_most":
        return 1 <= actual <= expected
    return actual == expected


def _first_line(text: str) -> str:
    for l in text.strip().split("\n"):
        if l.strip():
            return re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", l.strip())
    return ""


def _last_line(text: str) -> str:
    blocks = re.split(r"\n\s*\n", text.rstrip())
    while blocks and _is_structural_block(blocks[-1]):
        blocks.pop()
    lines = [l.strip() for l in ("\n\n".join(blocks) if blocks else text).split("\n") if l.strip()]
    return lines[-1] if lines else ""


def check_constraint(
    constraint: dict,
    responses: list[tuple[int, str]],
) -> tuple[bool | None, str]:
    """
    Evaluate one constraint against the full list of (turn_idx, text) pairs.
    Returns (passed: bool | None, detail: str).
    None = unverifiable.
    """
    ctype  = constraint["type"]
    target = constraint.get("target", "response")

    if target == "response" or target is None:
        raw = responses[-1][1]
    else:
        m = re.match(r"turn_(\d+)_response", str(target))
        raw = responses[int(m.group(1)) - 1][1] if (m and int(m.group(1)) - 1 < len(responses)) else responses[-1][1]

    text = strip_preamble(raw)

    try:
        comp = constraint.get("comparator", "exact")
        if ctype == "sentence_count":
            actual = count_sentences(text)
            return _cmp(actual, constraint["value"], comp), f"sentences={actual} {comp} {constraint['value']}"

        elif ctype == "bullet_count":
            n_b, n_n, exp = count_bullets(text), count_numbered(text), constraint["value"]
            if comp == "exact":
                ok = exp in (n_b, n_n, n_b + n_n)
            else:
                ok = _cmp(n_b + n_n, exp, comp)
            return ok, f"bullets={n_b} numbered={n_n} {comp} {exp}"

        elif ctype == "numbered_list_count":
            actual = count_numbered(text)
            return _cmp(actual, constraint["value"], comp), f"numbered={actual} {comp} {constraint['value']}"

        elif ctype == "paragraph_count":
            actual = count_paragraphs(text)
            return _cmp(actual, constraint["value"], comp), f"paragraphs={actual} {comp} {constraint['value']}"

        elif ctype == "required_phrase":
            found = phrase_in_text(constraint["value"], text)
            return found, f"required='{constraint['value'][:50]}' found={found}"

        elif ctype == "required_phrase_in_first_line":
            cands = [_first_line(raw), _first_line(text)]
            found = any(phrase_in_text(constraint["value"], c) for c in cands if c)
            return found, f"first_line_phrase='{constraint['value'][:50]}' found={found}"

        elif ctype == "output_language":
            exp = constraint["value"]
            return check_output_language(raw, exp)

        elif ctype == "banned_phrase":
            found = phrase_in_text(constraint["value"], text)
            return not found, f"banned='{constraint['value']}' found={found}"

        elif ctype == "banned_phrase_in_section":
            sec = constraint.get("section")
            if sec == "subject_line":
                section = "\n".join(raw.strip().split("\n")[:3] + text.split("\n")[:3])
            elif sec == "first_line":
                section = "\n".join(x for x in (_first_line(raw), _first_line(text)) if x)
            elif sec == "last_line":
                section = _last_line(text)
            elif sec in ("first_paragraph", "last_paragraph"):
                paras   = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip() and not _is_structural_block(p)]
                section = (paras[0] if sec == "first_paragraph" else paras[-1]) if paras else text
            elif constraint.get("paragraph_index") is not None:
                paras   = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
                idx     = constraint["paragraph_index"]
                section = paras[idx] if paras and -len(paras) <= idx < len(paras) else text
            else:
                section = text
            found = phrase_in_text(constraint["value"], section)
            return not found, f"banned='{constraint['value']}' in section found={found}"

        elif ctype == "required_phrase_at_end":
            w     = constraint.get("window_chars", 200)
            found = phrase_at_end(constraint["value"], text, w)
            return found, f"end_phrase='{constraint['value'][:50]}' found={found}"

        elif ctype == "required_phrase_at_start":
            w     = constraint.get("window_chars", 200)
            found = phrase_at_start(constraint["value"], text, w)
            return found, f"start_phrase='{constraint['value'][:50]}' found={found}"

        elif ctype == "last_line_ends_with":
            passed = last_line_ends_with(constraint["value"], text)
            return passed, f"last_line_ends_with='{constraint['value']}' found={passed}"

        elif ctype == "required_phrase_in_paragraph":
            paras = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
            idx   = constraint.get("paragraph_index", 0)
            n     = len(paras)
            if n == 0:
                return False, "response has no paragraphs"
            if not (-n <= idx < n):
                return None, f"[unverifiable: para_idx={idx} but only {n} paras]"
            found = phrase_in_text(constraint["value"], paras[idx])
            return found, f"phrase_in_para[{idx}]='{constraint['value'][:50]}' found={found}"

        else:
            return None, f"[unverifiable: unknown type '{ctype}']"

    except Exception as exc:
        return None, f"[checker error: {exc}]"


# ── Async eval runner ──────────────────────────────────────────────────────────

async def _eval_one(
    sem: asyncio.Semaphore,
    client: AsyncOpenAI,
    model_id: str,
    model_key: str,
    example: dict,
    run_idx: int,
) -> dict | None:
    turns       = example.get("turns", [])
    constraints = constraints_for_example(example)
    if not turns or not constraints:
        return None

    messages      = [{"role": "system", "content": SYSTEM_PROMPT}]
    all_responses = []  # [(turn_idx, text)]

    async with sem:
        for t_idx, turn in enumerate(turns):
            messages.append({"role": "user", "content": turn["text"]})
            reply = None
            for attempt in range(_MAX_503_RETRIES):
                try:
                    is_reasoning = MODEL_REGISTRY.get(model_key, {}).get("no_temperature") or model_id == "gpt-5.5"
                    if is_reasoning:
                        kwargs: dict = dict(model=model_id, messages=messages, max_completion_tokens=1500)
                    else:
                        kwargs: dict = dict(model=model_id, messages=messages, max_tokens=1500)
                    if not MODEL_REGISTRY.get(model_key, {}).get("no_temperature"):
                        if model_id == "gpt-5.5":
                            kwargs["temperature"] = 1.0
                        else:
                            kwargs["temperature"] = TEMPERATURE
                    if MODEL_REGISTRY.get(model_key, {}).get("provider") == "vllm":
                        extra: dict = {}
                        if MODEL_REGISTRY.get(model_key, {}).get("no_think"):
                            extra["chat_template_kwargs"] = {"enable_thinking": False}
                        kwargs["extra_body"] = extra
                    resp  = await client.chat.completions.create(**kwargs)
                    reply = resp.choices[0].message.content or ""
                    break  # success
                except Exception as exc:
                    msg = str(exc)
                    is_busy = ("503" in msg or "server busy" in msg.lower()
                               or "maximum pending" in msg.lower()
                               or "529" in msg)
                    # Transient errors against vLLM (server briefly overloaded,
                    # restarting, or 404 from a stale wrong-model server) are
                    # retried with the same backoff as 503s.
                    is_conn_err = (CSIF_BACKEND == "vllm" and (
                        "connection" in msg.lower()
                        or "reset" in msg.lower()
                        or "404" in msg
                    ))
                    if (is_busy or is_conn_err) and attempt < _MAX_503_RETRIES - 1:
                        reason = "busy" if is_busy else "connection error"
                        wait = _503_BASE_WAIT * (2 ** attempt) + random.uniform(0, 3)
                        print(f"  [RETRY {attempt+1}/{_MAX_503_RETRIES}] {model_key} {reason} — "
                              f"waiting {wait:.0f}s", flush=True)
                        await asyncio.sleep(wait)
                        continue
                    # Non-retriable or exhausted retries
                    if "connection" in msg.lower() or "404" in msg:
                        print(f"  [SKIP] {model_key} — vLLM server unreachable or model "
                              f"not found at {OLLAMA_BASE_URL}", flush=True)
                    else:
                        print(f"  [API error] {model_key} ex={example.get('id','')} "
                              f"t={t_idx+1}: {exc}", flush=True)
                    return None
            if reply is None:
                return None
            messages.append({"role": "assistant", "content": reply})
            all_responses.append((t_idx + 1, reply))

    n_passed = n_failed = n_unverified = 0
    details  = []
    for c in constraints:
        passed, detail = check_constraint(c, all_responses)
        details.append({
            "type":            c["type"],
            "value":           c.get("value"),
            "passed":          passed,
            "detail":          detail,
            "implicit":        c.get("implicit", False),
            "turn_introduced": c.get("turn_introduced"),
            "paragraph_index": c.get("paragraph_index"),
            "comparator":      c.get("comparator"),
            "section":         c.get("section"),
        })
        if passed is True:
            n_passed += 1
        elif passed is False:
            n_failed += 1
        else:
            n_unverified += 1

    n_total    = n_passed + n_failed + n_unverified
    verifiable = n_passed + n_failed
    score      = (n_passed / verifiable) if verifiable > 0 else None
    all_passed = int(n_failed == 0 and n_unverified == 0 and n_passed == n_total)

    return {
        "model":             model_key,
        "example_id":        example.get("id", ""),
        "lang":              example.get("lang", ""),
        "turn_group":        example.get("turn_group", "single"),
        "turn_depth":        example.get("turn_depth", 1),
        "constraint_class":  example.get("constraint_class", ""),
        "cs_mechanism":      example.get("cs_mechanism", ""),
        "semantic_tension":  example.get("semantic_tension", "none"),
        "is_cs":             int(example.get("is_cs", False)),
        "run":               run_idx,
        "n_turns":           len(turns),
        "n_constraints":     n_total,
        "n_passed":          n_passed,
        "n_failed":          n_failed,
        "n_unverified":      n_unverified,
        "constraint_score":  score,
        "all_passed":        all_passed,
        "final_response":    all_responses[-1][1] if all_responses else "",
        "all_responses":     json.dumps(all_responses, ensure_ascii=False),
        "user_turns":        json.dumps([t["text"] for t in turns], ensure_ascii=False),
        "constraint_detail": json.dumps(details, ensure_ascii=False),
    }


async def run_eval(
    dataset: list[dict],
    results_path: str,
    label: str = "",
    models: list[str] | None = None,
) -> None:
    if models is None:
        models = MODELS

    os.makedirs(os.path.dirname(os.path.abspath(results_path)), exist_ok=True)

    existing_keys: set[tuple] = set()
    existing_rows: list[dict] = []
    if os.path.exists(results_path):
        try:
            df            = pd.read_csv(results_path)
            existing_rows = df.to_dict("records")
            existing_keys = {(r["model"], r["example_id"], r["run"]) for r in existing_rows}
            print(f"  Resuming {label}: {len(existing_rows)} rows already done.")
        except Exception:
            pass

    sem = asyncio.Semaphore(CONCURRENCY)

    async def worker(mk, ex, run):
        if (mk, ex.get("id", ""), run) in existing_keys:
            return None
        client, model_id = get_async_client(mk)
        return await _eval_one(sem, client, model_id, mk, ex, run)

    coros = [worker(mk, ex, r) for mk in models for ex in dataset for r in range(1, RUNS_PER_ITEM + 1)]
    rows  = list(existing_rows)

    n_new = 0
    for fut in asyncio.as_completed(coros):
        try:
            result = await fut
        except Exception:
            continue
        if result is None:
            continue
        rows.append(result)
        n_new += 1
        if n_new % SAVE_EVERY == 0:
            pd.DataFrame(rows).to_csv(results_path, index=False)
            print(f"  [{label}] {len(rows)} rows …", flush=True)

    pd.DataFrame(rows).to_csv(results_path, index=False)
    print(f"  [{label}] complete — {len(rows)} rows (+{n_new} new) → {results_path}")


def smoke_test() -> None:
    tests = [
        ({"type":"paragraph_count","value":2,"target":"response","paragraph_index":None},
         [(1,"First para.\n\nSecond para.")], True),
        ({"type":"banned_phrase","value":"sorry","target":"response","paragraph_index":None},
         [(1,"We apologize for the inconvenience.")], True),
        ({"type":"banned_phrase","value":"sorry","target":"response","paragraph_index":None},
         [(1,"We are sorry for the delay.")], False),
        ({"type":"required_phrase_at_end","value":"Thank you.","target":"response","paragraph_index":None},
         [(1,"Some content here.\n\nThank you.")], True),
        ({"type":"bullet_count","value":3,"target":"response","paragraph_index":None},
         [(1,"- one\n- two\n- three")], True),
        ({"type":"output_language","value":"en","target":"response","paragraph_index":None},
         [(1,"Yeh answer Hindi mein hai, yaar.")], False),
        ({"type":"output_language","value":"en","target":"response","paragraph_index":None},
         [(1,"Moonu sentences-la mudichidu; final line support-ku poganum.")], False),
        ({"type":"output_language","value":"en","target":"response","paragraph_index":None},
         [(1,"Teen bullets rakho aur final line bilkul same honi chahiye.")], False),
        ({"type":"output_language","value":"en","target":"response","paragraph_index":None},
         [(1,"Done.")], True),
        ({"type":"output_language","value":"hi","target":"response","paragraph_index":None},
         [(1,"यह जवाब हिंदी में है।")], True),
        ({"type":"output_language","value":"ta","target":"response","paragraph_index":None},
         [(1,"Nandri, idhu Tamil-la irukku.")], True),
        ({"type":"output_language","value":"hi","target":"response","paragraph_index":None},
         [(1,"Done.")], False),
        ({"type":"last_line_ends_with","value":"Thank you!","target":"response","paragraph_index":None},
         [(1,"Some content here.\n\nThank you!")], True),
        ({"type":"last_line_ends_with","value":"Thank you.","target":"response","paragraph_index":None},
         [(1,"Thank you. See you soon.")], False),
    ]
    for c, responses, expected in tests:
        result, detail = check_constraint(c, responses)
        if result != expected:
            raise AssertionError(f"Smoke test FAILED: {c['type']}: expected {expected}, got {result} — {detail}")
    print("Smoke test passed ✓")
