"""LoRA SFT on verified (code-switched prompt -> English-twin reply) conversations.
One training example per assistant turn, with the prompt rendered exactly as at inference
(Qwen3 non-thinking template), loss on the reply tokens only."""
import json, argparse, random, torch, math
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/train_targets.json")
ap.add_argument("--out", default="ckpt/sft_lora")
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n", type=int, default=None, help="use only the first n conversations")
ap.add_argument("--langs", default=None, help="comma-separated pair slugs to train on (e.g. hindi_english)")
ap.add_argument("--accum", type=int, default=1)
args = ap.parse_args()
random.seed(args.seed); torch.manual_seed(args.seed)

path = qwen3_8b_path()
tok = AutoTokenizer.from_pretrained(path)
data = json.load(open(args.data))
if args.langs:
    keep = {l.replace("_english", "").capitalize() + "-English" for l in args.langs.split(",")}
    data = [d for d in data if d["lang"] in keep]
if args.n:
    data = data[:args.n]

rows = []  # (prompt_ids, completion_ids)
for ex in data:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for u, a in zip(ex["user_turns"], ex["chosen"]):
        msgs.append({"role": "user", "content": u})
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                         **CHAT_KW)
        p = tok(prompt, add_special_tokens=False)["input_ids"]
        c = tok(a + END_TOKEN, add_special_tokens=False)["input_ids"]
        if len(p) + len(c) <= 4096:
            rows.append((p, c))
        msgs.append({"role": "assistant", "content": a})
print(f"{len(data)} conversations -> {len(rows)} (prompt, reply) training pairs", flush=True)

model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0},
                                             attn_implementation="sdpa")
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
        target_modules=LORA_TARGETS,
        task_type="CAUSAL_LM"))
model.print_trainable_parameters()
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
steps = args.epochs * math.ceil(len(rows) / (args.bs * args.accum))
sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)

def batchify(batch):
    L = max(len(p) + len(c) for p, c in batch)
    ids = torch.full((len(batch), L), tok.pad_token_id); lab = torch.full((len(batch), L), -100)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, (p, c) in enumerate(batch):
        n = len(p) + len(c)
        ids[i, :n] = torch.tensor(p + c); lab[i, len(p):n] = torch.tensor(c); att[i, :n] = 1
    return ids.cuda(), lab.cuda(), att.cuda()

model.train(); step = 0; micro = 0
for ep in range(args.epochs):
    random.shuffle(rows)
    # sort within chunks by length to cut padding
    chunks = [sorted(rows[i:i + args.bs * 8], key=lambda r: len(r[0]) + len(r[1]))
              for i in range(0, len(rows), args.bs * 8)]
    batches = [c[j:j + args.bs] for c in chunks for j in range(0, len(c), args.bs)]
    random.shuffle(batches)
    for b in batches:
        ids, lab, att = batchify(b)
        # logits only at supervised positions (full-vocab logits for every token do not fit)
        inner = model.base_model.model
        hid = inner.model(input_ids=ids, attention_mask=att).last_hidden_state
        tgt = lab[:, 1:]; m = tgt != -100
        logits = inner.lm_head(hid[:, :-1][m]).float()
        loss = torch.nn.functional.cross_entropy(logits, tgt[m])
        (loss / args.accum).backward()
        micro += 1
        if micro % args.accum:
            continue
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % 10 == 0:
            print(f"ep {ep} step {step}/{steps} loss {loss.item():.4f}", flush=True)
model.save_pretrained(args.out)
print("saved adapter", args.out, flush=True)
# merge into full weights so evaluation does not depend on vLLM LoRA serving
merged = model.merge_and_unload()
merged.save_pretrained(args.out + "_merged", safe_serialization=True)
tok.save_pretrained(args.out + "_merged")
print("saved merged", args.out + "_merged")
