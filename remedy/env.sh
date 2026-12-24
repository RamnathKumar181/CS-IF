# source before running remedy scripts (adjust to your machine)
export CSIF_PYTHON=${CSIF_PYTHON:-python}
export TMPDIR=${TMPDIR:-/tmp}
export VLLM_RPC_BASE_PATH=${VLLM_RPC_BASE_PATH:-$TMPDIR/vllm_ipc}
export VLLM_ATTENTION_BACKEND=TRITON_ATTN_VLLM_V1
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
