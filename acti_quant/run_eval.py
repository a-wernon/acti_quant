"""Downstream-accuracy entrypoint via lm-eval-harness, with compression hooks
installed for the duration of evaluation.

This is the slower phase-2 confirmation: once run_ppl.py identifies promising
configs by PPL/KL, spot-check them on real tasks.

Example (GPU box):
    uv run python -m acti_quant.run_eval \
        --precision fp8 --num-cuts 2 --mode residual_split --bits 4 \
        --tasks hellaswag --limit 200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .compress import CompressionConfig
from .cuts import parse_explicit_cuts, place_cuts
from .hooks import HookManager
from .model import DEFAULT_MODEL, load_model, resolve_layers


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Downstream accuracy under activation compression")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--precision", choices=["fp8", "bf16"], default="fp8")
    p.add_argument("--dry-run", action="store_true")

    p.add_argument("--num-cuts", type=int, default=0)
    p.add_argument("--cut-layers", default=None)
    p.add_argument("--mode", choices=["full", "residual_split"], default="full")
    p.add_argument("--bits", type=int, default=16, choices=[16, 8, 6, 4, 3, 2])
    p.add_argument("--granularity", default="per_token",
                   choices=["per_tensor", "per_token", "per_channel"])
    p.add_argument("--topk", type=float, default=None)
    p.add_argument("--baseline-dtype", choices=["fp8", "bf16"], default="fp8")

    p.add_argument("--tasks", default="hellaswag", help="comma-separated lm-eval tasks")
    p.add_argument("--limit", type=int, default=200, help="examples per task")
    p.add_argument("--batch-size", default="auto")
    p.add_argument("--out", default="results/eval.jsonl")
    return p


def main(argv=None) -> dict:
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    args = build_parser().parse_args(argv)

    loaded = load_model(args.model, precision=args.precision, dry_run=args.dry_run)
    model, tok = loaded.model, loaded.tokenizer
    layers = resolve_layers(model)
    num_layers = len(layers)

    if args.cut_layers:
        cut_idxs = parse_explicit_cuts(args.cut_layers, num_layers)
    else:
        cut_idxs = place_cuts(num_layers, args.num_cuts)

    cfg = CompressionConfig(
        bits=args.bits, granularity=args.granularity,
        topk_frac=args.topk, baseline_dtype=args.baseline_dtype,
    )

    manager = HookManager(layers, cut_idxs, cfg, args.mode) if cut_idxs else None
    try:
        lm = HFLM(pretrained=model, tokenizer=tok, batch_size=args.batch_size)
        results = simple_evaluate(
            model=lm,
            tasks=args.tasks.split(","),
            limit=args.limit,
        )
    finally:
        if manager is not None:
            manager.remove()

    row = {
        "model": args.model,
        "precision": args.precision,
        "num_cuts": len(cut_idxs),
        "cut_layers_1based": [i + 1 for i in cut_idxs],
        "mode": args.mode if cut_idxs else "baseline",
        "bits": args.bits,
        "topk_frac": args.topk,
        "tasks": args.tasks,
        "limit": args.limit,
        "results": results.get("results", {}),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a") as f:
        f.write(json.dumps(row) + "\n")

    print(json.dumps(row["results"], indent=2))
    return row


if __name__ == "__main__":
    main()
