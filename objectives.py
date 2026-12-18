"""Auxiliary training on pairs of deviations within the same recording run."""

import torch
from torch.nn.functional import softplus

RANK_WEIGHT = 0.05
TEMPERATURE = 0.20


def pair_loss(prediction, observed, run):
    """Average logistic loss over unordered non-tied pairs in a mini-batch."""
    sign = (observed[:, None] - observed[None, :]).sign()
    eligible = (run[:, None] == run[None, :]).triu(1) & (sign != 0)
    margin = sign * (prediction[:, None] - prediction[None, :])
    values = softplus(-margin / TEMPERATURE)
    return (values * eligible).sum() / eligible.sum().clamp_min(1)
