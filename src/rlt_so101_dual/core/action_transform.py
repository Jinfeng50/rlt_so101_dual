"""Action-space transform shared by TD targets, actor Q queries and execution."""

from __future__ import annotations

import math

import torch


def constrain_action(
    action: torch.Tensor, reference: torch.Tensor, clip_delta: float | None = None,
) -> torch.Tensor:
    """QUANTILES is not a bounded action space; only apply the configured delta bound."""
    if clip_delta is None:
        return action
    if not math.isfinite(clip_delta) or clip_delta < 0:
        raise ValueError("action_clip_delta must be finite and nonnegative")
    return reference + (action - reference).clamp(-clip_delta, clip_delta)
