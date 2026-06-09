"""Cut-point placement.

A "cut" is a layer boundary where, in the real pipeline-parallel system, the
activation would be shipped to the next GPU. We place ``num_cuts`` cuts at even
fractions of the model depth so a single cut sits in the middle, two cuts at the
thirds, etc. The cut index is the *layer after which* the activation is sent
(i.e. we hook that layer's output).
"""

from __future__ import annotations


def place_cuts(num_layers: int, num_cuts: int) -> list[int]:
    """Return sorted layer indices (0-based) after which to cut.

    Even-fraction placement: cut i sits at round(num_layers * (i+1)/(num_cuts+1)),
    expressed as a *layer index* (subtract 1 so it names the layer whose output
    is sent). For 48 layers:
        1 -> [23]            (output of layer 24, the middle)
        2 -> [15, 31]        (thirds)
        3 -> [11, 23, 35]    (quarters)

    These are reported 1-based in user-facing logs (24 / 16,32 / 12,24,36)."""
    if num_cuts <= 0:
        return []
    if num_cuts >= num_layers:
        raise ValueError(f"num_cuts ({num_cuts}) must be < num_layers ({num_layers})")

    cuts: list[int] = []
    for i in range(1, num_cuts + 1):
        boundary = round(num_layers * i / (num_cuts + 1))  # 1-based layer count
        idx = boundary - 1                                  # 0-based layer index
        idx = max(0, min(num_layers - 1, idx))
        cuts.append(idx)
    # de-dup in case rounding collides on tiny models (dry-run)
    return sorted(set(cuts))


def parse_explicit_cuts(spec: str, num_layers: int) -> list[int]:
    """Parse a ``--cut-layers`` override like "12,24,36" into 0-based indices.

    Accepts 1-based layer numbers (matching the user-facing convention) and
    converts to 0-based internal indices."""
    idxs = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        n = int(tok)
        idx = n - 1
        if not (0 <= idx < num_layers):
            raise ValueError(f"cut layer {n} out of range 1..{num_layers}")
        idxs.append(idx)
    return sorted(set(idxs))
