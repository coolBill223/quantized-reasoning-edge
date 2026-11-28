#!/bin/bash
# HF BF16 checkpoint -> GGUF BF16 (convert_hf_to_gguf.py) -> Q8_0 / Q4_K_M / Q3_K_M (llama-quantize,
# no imatrix). Usage: gguf_convert.sh [HF model dir] ["quant types"] (default: the 1.5B, Q8_0 Q4_K_M Q3_K_M).
# Skips files that exist; writes to .tmp and renames, so a crash leaves no half file.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
SRC=${1:-modelzoo/DeepSeek-R1/DeepSeek-R1-Distill-Qwen-1.5B}
QUANTS=${2:-Q8_0 Q4_K_M Q3_K_M}
DST=outputs/modelzoo/gguf
NAME=$(basename $SRC)
LLAMA=third_party/llama.cpp
mkdir -p $DST
if [ ! -f $DST/$NAME-BF16.gguf ]; then
  echo "[convert BF16]"
  PYTHONPATH=$LLAMA/gguf-py python $LLAMA/convert_hf_to_gguf.py $SRC --outtype bf16 \
    --outfile $DST/$NAME-BF16.gguf.tmp || exit 1
  mv $DST/$NAME-BF16.gguf.tmp $DST/$NAME-BF16.gguf
fi
for q in $QUANTS; do
  [ -f $DST/$NAME-$q.gguf ] && continue
  echo "[quantize $q]"
  $LLAMA/build/bin/llama-quantize $DST/$NAME-BF16.gguf $DST/$NAME-$q.gguf.tmp $q || exit 1
  mv $DST/$NAME-$q.gguf.tmp $DST/$NAME-$q.gguf
done
ls -la $DST
