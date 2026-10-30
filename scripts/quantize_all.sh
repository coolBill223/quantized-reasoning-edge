#!/bin/bash
# AWQ + GPTQ, W4/W3 g128 (GPTQ needs datasets/gen_data from scripts/gen_calib.sh).
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
rc=0
ts=$(date +%Y%m%d-%H%M%S)
for method in awq gptq; do
  for bits in 4 3; do
    echo "[$method w$bits] -> logs/quant_${method}_w${bits}_${ts}.log"
    python scripts/quantize.py --method $method --bits $bits > logs/quant_${method}_w${bits}_${ts}.log 2>&1
    s=$?; echo "[$method w$bits] exit $s"; [ $s -ne 0 ] && rc=1
  done
done
exit $rc
