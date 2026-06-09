#!/usr/bin/env bash
# Example sweep over (num-cuts x bits x mode), with optional top-k.
# Edit and run on the GPU box. Each invocation appends one row to results/sweep.jsonl.
#
# Usage: bash scripts/sweep.sh
set -euo pipefail

OUT=results/sweep.jsonl
PREC=fp8
RUN() { uv run python -m acti_quant.run_ppl --precision "$PREC" --out "$OUT" --measure-kl "$@"; }

# 0) clean baseline (anchors all deltas)
RUN --num-cuts 0

# 1) bit-width x cuts x mode sweep
for cuts in 1 2 3; do
  for bits in 8 6 4 3; do
    for mode in full residual_split; do
      RUN --num-cuts "$cuts" --bits "$bits" --mode "$mode"
    done
  done
done

# 2) top-k sparsification (combined with a mid bit-width) — uncomment to include
# for cuts in 1 2 3; do
#   for topk in 0.5 0.25 0.1; do
#     for mode in full residual_split; do
#       RUN --num-cuts "$cuts" --bits 8 --topk "$topk" --mode "$mode"
#     done
#   done
# done

echo "Done. Results in $OUT"
