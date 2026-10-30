# Source before running anything.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$REPO/.venv/bin:$PATH"
export HF_HUB_OFFLINE=1
# FlashInfer's top-p sampler is JIT-compiled and needs a matching CUDA toolkit (none installed);
# vLLM's PyTorch sampler implements the same top-p sampling without compilation.
export VLLM_USE_FLASHINFER_SAMPLER=0
