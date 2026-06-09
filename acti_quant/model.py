"""Model + tokenizer loading and decoder-layer resolution.

Three load paths:
  --precision fp8   : the as-deployed FP8 checkpoint (requires a CUDA GPU)
  --precision bf16  : clean bf16 baseline (isolates activation-compression error)
  --dry-run         : a tiny *random* Qwen3-MoE on CPU so the whole harness
                      (cuts, hooks, metrics, byte accounting, JSON) can be
                      smoke-tested with no GPU. Numbers are meaningless.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

DEFAULT_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"


@dataclass
class LoadedModel:
    model: object
    tokenizer: object
    device: str
    is_dry_run: bool


def resolve_layers(model):
    """Return the ModuleList of decoder layers for a Qwen3-MoE causal LM."""
    # Qwen3MoeForCausalLM -> .model (Qwen3MoeModel) -> .layers
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        raise AttributeError("could not locate decoder layers at model.model.layers")
    return layers


def _build_dry_run():
    """Tiny random Qwen3-MoE on CPU: 6 layers, hidden 64, small experts."""
    from transformers import AutoTokenizer
    from transformers.models.qwen3_moe import Qwen3MoeConfig, Qwen3MoeForCausalLM

    cfg = Qwen3MoeConfig(
        vocab_size=2048,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=8,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        max_position_embeddings=512,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    model = Qwen3MoeForCausalLM(cfg).to(torch.float32).eval()
    # Reuse the real tokenizer for realistic token ids; fall back to gpt2 if offline.
    try:
        tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
    except Exception:
        tok = AutoTokenizer.from_pretrained("gpt2")
    return model, tok


def load_model(
    model_name: str = DEFAULT_MODEL,
    precision: str = "fp8",
    dry_run: bool = False,
) -> LoadedModel:
    if dry_run:
        model, tok = _build_dry_run()
        return LoadedModel(model=model, tokenizer=tok, device="cpu", is_dry_run=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA device. The fp8/bf16 paths require a GPU. "
            "Use --dry-run to smoke-test the harness on CPU."
        )

    tok = AutoTokenizer.from_pretrained(model_name)

    if precision == "fp8":
        # FP8 checkpoint carries its own quantization_config (compressed-tensors);
        # let transformers honor it. torch_dtype="auto" keeps non-quant tensors as shipped.
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype="auto", device_map="cuda"
        )
    elif precision == "bf16":
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="cuda"
        )
    else:
        raise ValueError(f"precision must be fp8|bf16, got {precision!r}")

    model.eval()
    return LoadedModel(model=model, tokenizer=tok, device="cuda", is_dry_run=False)
