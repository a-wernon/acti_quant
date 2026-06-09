# acti_quant — activation-compression quality ablation

Research harness to answer: **if we compress activations at 1–3 pipeline-parallel
cut points, how much does quality drop?** Built for `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8`
on a single H200, using HuggingFace Transformers (hooks + teacher-forced perplexity).
This is *not* the production pipeline — it tells you which compression configs are
acceptable before your colleagues port them into the real multi-GPU system.

## What it does

At each cut (a decoder-layer boundary) we install a forward hook that replaces the
layer output with a compressed reconstruction, then measure WikiText-2 perplexity,
KL vs the uncompressed model, and (separately) downstream accuracy.

Two compression knobs: **quantization** (`--bits` 8/6/4/3/2, `--granularity`) and
**top-k sparsification** (`--topk`), composable.

Two transfer modes:
- `full` — compress the whole layer output `h_{x+1}`.
- `residual_split` — the layer output is `h_{x+1} = f_{x+1} + h_x`. We keep the
  incoming residual `h_x` **exact** (it can be shipped uncompressed while `f_{x+1}`
  is still computing) and compress only the layer's own contribution `f_{x+1}`,
  which has smaller magnitude. Tests whether this avoids compounding error.

Verified: Qwen3-MoE layers are clean additive residuals, so `f = output − input`
holds exactly.

## Setup (GPU box, CUDA 12.8)

```bash
cd acti_quant
uv sync                 # pulls torch from the cu128 index (see pyproject.toml)
```

The **FP8 checkpoint requires a GPU** — it cannot load on CPU. For wiring checks
without a GPU, use `--dry-run` (tiny random model).

## Usage

```bash
# clean baseline (no hooks) — anchors all deltas
uv run python -m acti_quant.run_ppl --precision fp8 --num-cuts 0

# 2 cuts, residual-split, 4-bit, with KL
uv run python -m acti_quant.run_ppl \
    --precision fp8 --num-cuts 2 --mode residual_split --bits 4 --measure-kl

# top-k + quant combined
uv run python -m acti_quant.run_ppl \
    --precision fp8 --num-cuts 1 --bits 8 --topk 0.25 --mode full

# downstream accuracy spot-check (slower)
uv run python -m acti_quant.run_eval \
    --precision fp8 --num-cuts 2 --mode residual_split --bits 4 \
    --tasks hellaswag --limit 200

# full sweep
bash scripts/sweep.sh
```

Cut placement is automatic at even fractions (48 layers: 1→L24, 2→L16,L32,
3→L12,L24,L36). Override with `--cut-layers 12,24,36` (1-based).

Each run appends one JSON row to `results/*.jsonl` with ppl, kl, per-cut
bytes-on-wire and compression ratio.

## Smoke test (no GPU, local)

```bash
uv run python -m acti_quant.run_ppl --dry-run --num-cuts 2 --mode residual_split --bits 4
uv run python -m pytest tests/ -q
```

## Notes

- Baseline precision is FP8 as-deployed, so FP8 weight error mixes into the
  baseline. To isolate pure activation-compression error, re-run with
  `--precision bf16`.
- `--bits 16` is a pass-through (no quant error), useful as a control.
- The layer-output return shape differs across `transformers` versions (tuple
  vs bare tensor); the hook handles both. `pyproject.toml` pins a known-good range.
