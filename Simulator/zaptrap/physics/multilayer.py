"""Depth-weighted effective eps of the layer stack above the IDE."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class StackLayer:
    name: str
    thickness_m: float       # use 1.0 for semi-infinite top air
    eps_r: float
    tan_d: float = 0.0


def effective_eps_above(
    layers: list[StackLayer],
    h_pen_m: float,
) -> tuple[float, dict[str, float]]:
    """Effective eps above the IDE, weighting each layer by its share of field energy."""
    if h_pen_m <= 0:
        h_pen_m = 1e-6  # safety floor

    weights = []
    eps_vals = []
    contributions = {}
    depth = 0.0

    for layer in layers:
        d_bottom = depth
        d_top = depth + layer.thickness_m
        # Exponential decay weighting
        w = np.exp(-d_bottom / h_pen_m) - np.exp(-d_top / h_pen_m)
        weights.append(w)
        eps_vals.append(layer.eps_r)
        depth = d_top

    weights = np.asarray(weights, dtype=float)
    eps_vals = np.asarray(eps_vals, dtype=float)
    w_sum = weights.sum()
    if w_sum <= 0:
        return 1.0, {}

    eps_eff = float(np.sum(weights * eps_vals) / w_sum)

    # Per-layer normalized contribution (for diagnostic plots)
    for layer, w, eps in zip(layers, weights, eps_vals):
        contributions[layer.name] = float(w / w_sum * eps)

    return eps_eff, contributions


def stack_loss_tangent(
    layers: list[StackLayer],
    h_pen_m: float,
) -> float:
    """Composite loss tangent of the stack, weighted similarly."""
    if h_pen_m <= 0:
        h_pen_m = 1e-6
    weights = []
    tan_vals = []
    depth = 0.0
    for layer in layers:
        d_bottom = depth
        d_top = depth + layer.thickness_m
        w = np.exp(-d_bottom / h_pen_m) - np.exp(-d_top / h_pen_m)
        weights.append(w)
        tan_vals.append(layer.tan_d)
        depth = d_top
    weights = np.asarray(weights)
    tan_vals = np.asarray(tan_vals)
    if weights.sum() <= 0:
        return 0.0
    return float(np.sum(weights * tan_vals) / weights.sum())
