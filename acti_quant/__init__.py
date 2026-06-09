"""Activation-compression quality ablation harness.

Simulates compressing activations at pipeline-parallel cut points and measures
the impact on model quality (perplexity / KL / downstream accuracy).
"""

__all__ = ["compress", "cuts", "hooks", "model", "metrics"]
