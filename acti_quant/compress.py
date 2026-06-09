"""Compression primitives for simulating cross-GPU activation transfer.

Everything here is *fake* compression: we quantize-then-dequantize (or sparsify)
the activation so the model sees the reconstruction error, while reporting the
*realized byte cost* separately. That lets us trade quality against
bytes-on-wire without actually implementing a wire format.

Two knobs, composable (top-k first, then quantize the survivors):
  - quantization: symmetric absmax fake-quant at a given bit-width + granularity
  - top-k sparsification: keep the largest-magnitude fraction per token
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

GRANULARITIES = ("per_tensor", "per_token", "per_channel")


@dataclass
class CompressionConfig:
    """One compression setting applied at a cut point."""

    bits: int = 16            # 16 == bf16 pass-through (no quant error)
    granularity: str = "per_token"
    topk_frac: float | None = None   # None == dense; else keep this fraction per token
    baseline_dtype: str = "fp8"      # what the *uncompressed* transfer would cost: fp8|bf16

    def __post_init__(self) -> None:
        if self.granularity not in GRANULARITIES:
            raise ValueError(f"granularity must be one of {GRANULARITIES}, got {self.granularity!r}")
        if self.bits not in (16, 8, 6, 4, 3, 2):
            raise ValueError(f"bits must be one of 16/8/6/4/3/2, got {self.bits}")
        if self.topk_frac is not None and not (0.0 < self.topk_frac <= 1.0):
            raise ValueError(f"topk_frac must be in (0, 1], got {self.topk_frac}")
        if self.baseline_dtype not in ("fp8", "bf16"):
            raise ValueError(f"baseline_dtype must be fp8|bf16, got {self.baseline_dtype!r}")

    @property
    def is_identity(self) -> bool:
        """True when this config introduces no error (used for passthrough checks)."""
        return self.bits == 16 and self.topk_frac is None


def _absmax_scale(x: torch.Tensor, granularity: str) -> torch.Tensor:
    """Per-tensor / per-token / per-channel absmax, broadcastable against x.

    x is expected shape [..., hidden]. "per_token" reduces over the last dim
    (one scale per row); "per_channel" reduces over everything but the last dim
    (one scale per hidden channel)."""
    if granularity == "per_tensor":
        return x.abs().amax().clamp_min(1e-12)
    if granularity == "per_token":
        return x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    if granularity == "per_channel":
        reduce_dims = tuple(range(x.dim() - 1))
        return x.abs().amax(dim=reduce_dims, keepdim=True).clamp_min(1e-12)
    raise ValueError(granularity)


def quantize_dequant(x: torch.Tensor, bits: int, granularity: str = "per_token") -> torch.Tensor:
    """Symmetric absmax fake-quantization: returns x reconstructed after a round
    trip through ``bits``-bit integers (or fp8 for the fp8 path).

    bits == 16 is a no-op pass-through (the bf16 baseline)."""
    if bits == 16:
        return x

    # Dedicated fp8 path: cast to e4m3 and back. Note we treat "8" as int8 by
    # default; callers wanting fp8 semantics should pass bits=8 with the fp8
    # baseline — here we keep int-style absmax for a clean, hardware-agnostic
    # reconstruction that works identically on CPU (dry-run) and GPU.
    scale = _absmax_scale(x, granularity)
    qmax = float(2 ** (bits - 1) - 1)          # symmetric signed range
    q = torch.clamp(torch.round(x / scale * qmax), -qmax - 1, qmax)
    return q / qmax * scale


def quantize_fp8(x: torch.Tensor) -> torch.Tensor:
    """True fp8 (e4m3) round-trip. Only meaningful on hardware/dtypes that
    support it; used when baseline_dtype == 'fp8' and bits == 8 is requested as
    'native fp8' rather than int8. Falls back to int8 absmax if unsupported."""
    if hasattr(torch, "float8_e4m3fn"):
        try:
            return x.to(torch.float8_e4m3fn).to(x.dtype)
        except (RuntimeError, TypeError):
            pass
    return quantize_dequant(x, bits=8, granularity="per_token")


def topk_sparsify(x: torch.Tensor, k_frac: float) -> torch.Tensor:
    """Keep the top ``k_frac`` fraction of entries per token (last dim) by
    magnitude; zero the rest. Returns the dense reconstruction."""
    hidden = x.shape[-1]
    k = max(1, int(math.ceil(k_frac * hidden)))
    if k >= hidden:
        return x
    # threshold per row = k-th largest magnitude
    mag = x.abs()
    kth = torch.topk(mag, k, dim=-1).values[..., -1:].contiguous()
    mask = mag >= kth
    return x * mask


def compress(x: torch.Tensor, cfg: CompressionConfig) -> torch.Tensor:
    """Apply the configured compression (top-k then quant) and return the dense
    reconstruction the model should consume."""
    out = x
    if cfg.topk_frac is not None:
        out = topk_sparsify(out, cfg.topk_frac)
    if cfg.bits != 16:
        out = quantize_dequant(out, cfg.bits, cfg.granularity)
    return out


def baseline_nbytes(x: torch.Tensor, dtype: str = "fp8") -> int:
    """Bytes the *uncompressed* activation would cost on the wire."""
    bytes_per = 1 if dtype == "fp8" else 2  # fp8=1B, bf16=2B
    return x.numel() * bytes_per


def compressed_nbytes(x: torch.Tensor, cfg: CompressionConfig) -> int:
    """Realized payload bytes for transferring ``x`` under ``cfg``.

    Quantized values cost ``bits`` bits each. Top-k adds index overhead: per
    kept entry we need either an index (ceil(log2(hidden)) bits) or, if dense
    enough, a 1-bit-per-element bitmask — we charge the cheaper of the two."""
    hidden = x.shape[-1]
    n_tokens = x.numel() // hidden
    bits = cfg.bits if cfg.bits != 16 else 16

    if cfg.topk_frac is None:
        value_bits = x.numel() * bits
        return math.ceil(value_bits / 8)

    k = max(1, int(math.ceil(cfg.topk_frac * hidden)))
    value_bits = n_tokens * k * bits
    index_bits_explicit = n_tokens * k * max(1, math.ceil(math.log2(hidden)))
    index_bits_bitmask = n_tokens * hidden  # 1 bit per element
    index_bits = min(index_bits_explicit, index_bits_bitmask)
    return math.ceil((value_bits + index_bits) / 8)


def compression_ratio(x: torch.Tensor, cfg: CompressionConfig) -> float:
    """compressed / baseline. <1 means we save bandwidth."""
    base = baseline_nbytes(x, cfg.baseline_dtype)
    return compressed_nbytes(x, cfg) / max(1, base)
