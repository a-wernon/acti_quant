"""Quality metrics: WikiText-2 perplexity and KL vs an uncompressed reference.

Perplexity uses the standard sliding-window teacher-forced recipe. KL is the
mean per-token KL(reference || compressed) over the same text, where the
reference is a clean forward pass with the hooks disabled — far more sensitive
to small activation perturbations than PPL alone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class PPLResult:
    ppl: float
    nll: float
    n_tokens: int


def _wikitext_ids(tokenizer, max_chars: int | None = None) -> torch.Tensor:
    """Tokenize the WikiText-2 raw test split into one long id tensor."""
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    if max_chars is not None:
        text = text[:max_chars]
    enc = tokenizer(text, return_tensors="pt")
    return enc.input_ids


@torch.no_grad()
def perplexity(
    model,
    tokenizer,
    device: str = "cuda",
    max_len: int = 2048,
    stride: int = 1024,
    max_samples: int | None = None,
    input_ids: torch.Tensor | None = None,
) -> PPLResult:
    """Sliding-window teacher-forced perplexity on WikiText-2.

    ``max_samples`` caps the number of windows for a fast screen; ``input_ids``
    lets callers reuse a pre-tokenized corpus (e.g. dry-run random ids)."""
    if input_ids is None:
        # cap chars in fast runs so tokenization stays quick
        max_chars = None if max_samples is None else max_samples * max_len * 8
        input_ids = _wikitext_ids(tokenizer, max_chars=max_chars)
    input_ids = input_ids.to(device)
    seq_len = input_ids.size(1)

    nll_sum = 0.0
    n_tokens = 0
    prev_end = 0
    n_windows = 0
    for begin in range(0, seq_len, stride):
        end = min(begin + max_len, seq_len)
        trg_len = end - prev_end  # tokens newly scored in this window
        ids = input_ids[:, begin:end]
        targets = ids.clone()
        targets[:, :-trg_len] = -100  # only score the new tail

        out = model(ids, labels=targets)
        # HF returns mean NLL over scored tokens; multiply back to a sum.
        n_scored = (targets != -100).sum().item()
        nll_sum += out.loss.item() * n_scored
        n_tokens += n_scored

        prev_end = end
        n_windows += 1
        if end == seq_len:
            break
        if max_samples is not None and n_windows >= max_samples:
            break

    nll = nll_sum / max(1, n_tokens)
    return PPLResult(ppl=math.exp(nll), nll=nll, n_tokens=n_tokens)


@torch.no_grad()
def kl_vs_reference(
    model,
    hook_manager,
    tokenizer,
    device: str = "cuda",
    max_len: int = 1024,
    n_windows: int = 4,
    input_ids: torch.Tensor | None = None,
) -> float:
    """Mean per-token KL(reference || compressed).

    Reference = clean pass (hooks disabled), compressed = hooks enabled. Uses the
    first ``n_windows`` non-overlapping windows for a fast, sensitive screen."""
    if input_ids is None:
        input_ids = _wikitext_ids(tokenizer, max_chars=n_windows * max_len * 8)
    input_ids = input_ids.to(device)
    seq_len = input_ids.size(1)

    total_kl = 0.0
    total_tok = 0
    for w in range(n_windows):
        begin = w * max_len
        if begin >= seq_len:
            break
        ids = input_ids[:, begin : begin + max_len]
        if ids.size(1) < 2:
            break

        hook_manager.set_enabled(False)
        ref_logits = model(ids).logits.float()
        hook_manager.set_enabled(True)
        cmp_logits = model(ids).logits.float()

        ref_logp = torch.log_softmax(ref_logits, dim=-1)
        cmp_logp = torch.log_softmax(cmp_logits, dim=-1)
        # KL(ref || cmp) = sum_p p_ref * (logp_ref - logp_cmp)
        kl = (ref_logp.exp() * (ref_logp - cmp_logp)).sum(dim=-1)  # [B, T]
        total_kl += kl.sum().item()
        total_tok += kl.numel()

    return total_kl / max(1, total_tok)
