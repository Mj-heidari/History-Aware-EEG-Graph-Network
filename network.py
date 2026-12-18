"""A graph encoder with a participant-local memory of EEG and prior responses."""

import torch
from torch import nn


class RegionalGraph(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.project = nn.Linear(10, width)
        self.region = nn.Parameter(torch.randn(6, width) * 0.1)
        self.bias = nn.Parameter(torch.zeros(6, 6))
        self.mix = nn.TransformerEncoderLayer(
            width, 4, 2 * width, 0.1, "gelu", batch_first=True, norm_first=True
        )
        self.read = nn.Linear(width, 1, bias=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        nodes = self.project(x.reshape(-1, 6, 10)) + self.region
        h = self.mix(nodes, src_mask=self.bias)
        return self.norm((h * self.read(h).softmax(1)).sum(1)).reshape(*x.shape[:2], -1)


VARIANTS = ("behavior_memory", "current_graph", "unpaired_graph", "paired_graph")


class ResponseMemory(nn.Module):
    def __init__(self, kind, n_features, width=32):
        super().__init__()
        if kind not in VARIANTS:
            raise ValueError(kind)
        self.kind = kind
        self.beh = nn.Sequential(
            nn.Linear(n_features, width), nn.GELU(), nn.Linear(width, width)
        )
        self.outcome = nn.Linear(3, width)
        self.lag = nn.Parameter(torch.randn(10, width) * 0.1)
        self.query = nn.Linear(2 * width, width)
        self.attend = nn.MultiheadAttention(width, 4, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(3 * width, width),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(width, 1),
        )
        nn.init.zeros_(self.head[-1].bias)
        nn.init.normal_(self.head[-1].weight, std=0.01)
        if kind != "behavior_memory":
            self.graph = RegionalGraph(width)

    def forward(self, x, valid, behavior, past):
        h = self.beh(behavior)
        current = torch.zeros_like(h)
        keys = self.lag.expand(len(h), -1, -1)
        values = self.outcome(past)
        if self.kind == "current_graph":
            current = self.graph(x[:, -1:])[:, 0]
        elif self.kind in ("unpaired_graph", "paired_graph"):
            g = self.graph(x)
            current = g[:, -1]
            previous = g[:, :-1]
            if self.kind == "unpaired_graph":
                # Pool valid past state before fusion to remove trial alignment.
                weights = valid[:, :-1, None].float()
                previous = (previous * weights).sum(1, keepdim=True) / weights.sum(
                    1, keepdim=True
                ).clamp_min(1)
            keys = keys + previous
            values = values + previous
        q = self.query(torch.cat([h, current], 1))
        context = self.attend(
            q[:, None],
            keys,
            values,
            key_padding_mask=~valid[:, :-1],
            need_weights=False,
        )[0][:, 0]
        return self.head(torch.cat([h, current, context], 1)).squeeze(-1)
