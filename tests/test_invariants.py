"""Math invariants that must hold regardless of hardware.

Run: uv run python -m pytest tests/ -q
"""

import torch

from acti_quant.compress import (
    CompressionConfig,
    compress,
    compressed_nbytes,
    compression_ratio,
    quantize_dequant,
    topk_sparsify,
)


def test_bits16_passthrough_is_exact():
    x = torch.randn(2, 8, 64)
    cfg = CompressionConfig(bits=16, topk_frac=None)
    assert torch.equal(compress(x, cfg), x)
    assert cfg.is_identity


def test_quant_round_trip_reduces_error_with_more_bits():
    x = torch.randn(4, 16, 128)
    err8 = (quantize_dequant(x, 8) - x).abs().mean()
    err4 = (quantize_dequant(x, 4) - x).abs().mean()
    err2 = (quantize_dequant(x, 2) - x).abs().mean()
    assert err8 < err4 < err2


def test_residual_split_only_quantizes_delta():
    # full(out) vs residual_split must differ exactly by how the quantizer
    # treats `out` vs `out - h_x`.
    torch.manual_seed(0)
    h_x = torch.randn(1, 4, 64)
    f = 0.05 * torch.randn(1, 4, 64)  # small layer contribution
    out = h_x + f
    cfg = CompressionConfig(bits=4)

    full = compress(out, cfg)
    split = h_x + compress(out - h_x, cfg)

    # the residual path keeps h_x exact, so the split reconstruction error is
    # bounded by the (smaller) delta's quant error — should be <= full error here
    err_full = (full - out).abs().mean()
    err_split = (split - out).abs().mean()
    assert err_split <= err_full + 1e-6


def test_topk_keeps_correct_count():
    x = torch.randn(1, 1, 100)
    y = topk_sparsify(x, 0.1)
    assert (y != 0).sum().item() == 10


def test_compressed_bytes_shrink_with_fewer_bits():
    x = torch.randn(1, 128, 2048)
    b8 = compressed_nbytes(x, CompressionConfig(bits=8))
    b4 = compressed_nbytes(x, CompressionConfig(bits=4))
    assert b4 < b8
    # 4-bit dense vs fp8 baseline (1B/elem) ~ 0.5 ratio
    r = compression_ratio(x, CompressionConfig(bits=4, baseline_dtype="fp8"))
    assert 0.45 < r < 0.55


def test_topk_adds_index_overhead():
    x = torch.randn(1, 128, 2048)
    dense = compressed_nbytes(x, CompressionConfig(bits=8))
    sparse = compressed_nbytes(x, CompressionConfig(bits=8, topk_frac=0.5))
    # half the values but plus indices -> still well under dense
    assert sparse < dense
