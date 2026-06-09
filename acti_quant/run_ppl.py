"""Main entrypoint: one compression config -> one JSONL result row.

Example (GPU box):
    uv run python -m acti_quant.run_ppl \
        --precision fp8 --num-cuts 2 --mode residual_split --bits 4 --measure-kl

Baseline (no hooks) to anchor deltas:
    uv run python -m acti_quant.run_ppl --precision fp8 --num-cuts 0

Local smoke test (no GPU):
    uv run python -m acti_quant.run_ppl --dry-run --num-cuts 2 --mode residual_split --bits 4
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from .compress import CompressionConfig
from .cuts import parse_explicit_cuts, place_cuts
from .hooks import HookManager
from .metrics import kl_vs_reference, perplexity
from .model import DEFAULT_MODEL, load_model, resolve_layers


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Activation-compression PPL/KL ablation")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--precision", choices=["fp8", "bf16"], default="fp8")
    p.add_argument("--dry-run", action="store_true", help="tiny random CPU model")

    p.add_argument("--num-cuts", type=int, default=0, help="0 = clean baseline")
    p.add_argument("--cut-layers", default=None, help="explicit 1-based indices, e.g. 12,24,36")
    p.add_argument("--mode", choices=["full", "residual_split"], default="full")

    p.add_argument("--bits", type=int, default=16, choices=[16, 8, 6, 4, 3, 2])
    p.add_argument("--granularity", default="per_token",
                   choices=["per_tensor", "per_token", "per_channel"])
    p.add_argument("--topk", type=float, default=None, help="keep this fraction per token")
    p.add_argument("--baseline-dtype", choices=["fp8", "bf16"], default="fp8")

    p.add_argument("--measure-kl", action="store_true")
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--stride", type=int, default=1024)
    p.add_argument("--max-samples", type=int, default=None, help="cap PPL windows")

    p.add_argument("--out", default="results/run.jsonl")
    return p


def main(argv=None) -> dict:
    args = build_parser().parse_args(argv)

    loaded = load_model(args.model, precision=args.precision, dry_run=args.dry_run)
    model, tok, device = loaded.model, loaded.tokenizer, loaded.device
    layers = resolve_layers(model)
    num_layers = len(layers)

    # dry-run uses random ids (no dataset download / meaningful PPL)
    dry_ids = None
    if loaded.is_dry_run:
        torch.manual_seed(1)
        dry_ids = torch.randint(0, model.config.vocab_size, (1, 8 * args.max_len))

    if args.cut_layers:
        cut_idxs = parse_explicit_cuts(args.cut_layers, num_layers)
    else:
        cut_idxs = place_cuts(num_layers, args.num_cuts)

    cfg = CompressionConfig(
        bits=args.bits,
        granularity=args.granularity,
        topk_frac=args.topk,
        baseline_dtype=args.baseline_dtype,
    )

    t0 = time.time()
    manager = None
    kl = None
    if cut_idxs:
        manager = HookManager(layers, cut_idxs, cfg, args.mode)

    try:
        if manager is not None and args.measure_kl:
            kl = kl_vs_reference(
                model, manager, tok, device=device,
                max_len=min(1024, args.max_len), input_ids=dry_ids,
            )
            manager.set_enabled(True)

        ppl_res = perplexity(
            model, tok, device=device,
            max_len=args.max_len, stride=args.stride,
            max_samples=args.max_samples, input_ids=dry_ids,
        )

        cut_stats = []
        if manager is not None:
            for s in manager.stats():
                cut_stats.append({
                    "layer_idx_0based": s.layer_idx,
                    "layer_1based": s.layer_idx + 1,
                    "transferred_bytes": s.transferred_bytes,
                    "baseline_bytes": s.baseline_bytes,
                    "ratio": round(s.ratio, 5),
                })
    finally:
        if manager is not None:
            manager.remove()

    row = {
        "model": args.model,
        "precision": args.precision,
        "dry_run": loaded.is_dry_run,
        "num_layers": num_layers,
        "num_cuts": len(cut_idxs),
        "cut_layers_1based": [i + 1 for i in cut_idxs],
        "mode": args.mode if cut_idxs else "baseline",
        "bits": args.bits,
        "granularity": args.granularity,
        "topk_frac": args.topk,
        "baseline_dtype": args.baseline_dtype,
        "ppl": round(ppl_res.ppl, 6),
        "nll": round(ppl_res.nll, 6),
        "n_tokens": ppl_res.n_tokens,
        "kl": (round(kl, 8) if kl is not None else None),
        "mean_ratio": (round(sum(c["ratio"] for c in cut_stats) / len(cut_stats), 5)
                       if cut_stats else None),
        "cut_stats": cut_stats,
        "seconds": round(time.time() - t0, 2),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a") as f:
        f.write(json.dumps(row) + "\n")

    print(json.dumps(row, indent=2))
    return row


if __name__ == "__main__":
    main()
