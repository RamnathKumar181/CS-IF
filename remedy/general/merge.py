# Merge a remedy LoRA adapter into its base model: python merge.py <model> <adapter_dir> <out_dir>
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["REMEDY_MODEL"] = sys.argv[1]
import torch, common
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = common.qwen3_8b_path()
m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
m = PeftModel.from_pretrained(m, sys.argv[2]).merge_and_unload()
m.save_pretrained(sys.argv[3], safe_serialization=True)
AutoTokenizer.from_pretrained(base).save_pretrained(sys.argv[3])
print("merged", sys.argv[3])
