"""Forward hooks that simulate compressing an activation at a cut point.

We register a forward hook on each cut layer. The hook sees the layer's input
(``h_x``, the residual stream entering the layer) and its output
(``h_{x+1} = f_{x+1} + h_x``). Two modes:

  full           : send a compressed copy of the whole output.
                   new = compress(out)

  residual_split : exploit the additive residual. The incoming residual ``h_x``
                   is already known to the receiver (it can be shipped
                   uncompressed *while* f_{x+1} is still being computed), so we
                   only compress the layer's own contribution f = out - h_x:
                   new = h_x + compress(out - h_x)
                   Only ``f`` (smaller magnitude) pays quantization error.

Byte accounting: each hook records the realized payload size for what it would
have *transferred* (the compressed tensor in `full`, or just `f` in
`residual_split`) so the harness can report a bandwidth ratio per cut.

Qwen3MoeDecoderLayer.forward returns a bare tensor on transformers `main` but a
tuple on the 4.51-era checkpoint; the hook tolerates both.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .compress import CompressionConfig, baseline_nbytes, compress, compressed_nbytes


@dataclass
class CutStat:
    layer_idx: int
    transferred_bytes: int = 0
    baseline_bytes: int = 0
    n_calls: int = 0

    @property
    def ratio(self) -> float:
        return self.transferred_bytes / max(1, self.baseline_bytes)


@dataclass
class CompressionHook:
    """A removable forward hook applying compression at one cut layer."""

    layer_idx: int
    cfg: CompressionConfig
    mode: str = "full"  # full | residual_split
    enabled: bool = True
    stat: CutStat = field(init=False)
    _handle: object = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.mode not in ("full", "residual_split"):
            raise ValueError(f"mode must be full|residual_split, got {self.mode!r}")
        self.stat = CutStat(layer_idx=self.layer_idx)

    @staticmethod
    def _split_output(output):
        """Return (tensor, rewrap) so rewrap(new_tensor) restores original shape."""
        if isinstance(output, tuple):
            rest = output[1:]
            return output[0], (lambda new: (new, *rest))
        return output, (lambda new: new)

    def __call__(self, module, args, kwargs, output):
        if not self.enabled:
            return output

        out, rewrap = self._split_output(output)
        h_x = args[0] if args else kwargs.get("hidden_states")

        if self.mode == "residual_split":
            if h_x is None:
                raise RuntimeError(
                    f"residual_split needs the layer input but none found at layer {self.layer_idx}"
                )
            delta = out - h_x
            new = h_x + compress(delta, self.cfg)
            payload = delta  # only f is sent compressed; h_x rides the overlap for free
        else:  # full
            new = compress(out, self.cfg)
            payload = out

        # byte accounting on what actually crosses the wire
        self.stat.transferred_bytes += compressed_nbytes(payload.detach(), self.cfg)
        self.stat.baseline_bytes += baseline_nbytes(out.detach(), self.cfg.baseline_dtype)
        self.stat.n_calls += 1

        return rewrap(new.to(out.dtype))


class HookManager:
    """Installs/removes a set of CompressionHooks and aggregates their stats."""

    def __init__(self, layers, cut_idxs, cfg: CompressionConfig, mode: str):
        self.hooks: list[CompressionHook] = []
        self._handles = []
        for idx in cut_idxs:
            hook = CompressionHook(layer_idx=idx, cfg=cfg, mode=mode)
            handle = layers[idx].register_forward_hook(hook, with_kwargs=True)
            hook._handle = handle
            self.hooks.append(hook)
            self._handles.append(handle)

    def set_enabled(self, enabled: bool) -> None:
        for h in self.hooks:
            h.enabled = enabled

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def stats(self) -> list[CutStat]:
        return [h.stat for h in self.hooks]

    def __enter__(self) -> "HookManager":
        return self

    def __exit__(self, *exc) -> None:
        self.remove()
