"""Regional graph encoding and behavior-conditioned retrieval at two trial scales."""

import torch
from torch import nn


class GraphBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(6, 6))
        self.layer = nn.TransformerEncoderLayer(
            width, 4, 2 * width, 0.1, "gelu", batch_first=True, norm_first=True
        )

    def forward(self, nodes):
        return self.layer(nodes, src_mask=self.bias)


class MultiScaleGraph(nn.Module):
    """Output one EEG vector per trial. All lags refer to retained trials in the same run."""

    def __init__(self, variant, width=32):
        super().__init__()
        self.variant = variant
        self.project = nn.Linear(5, width)
        self.region = nn.Parameter(torch.randn(6, width) * 0.1)
        self.graph = nn.Sequential(
            GraphBlock(width), GraphBlock(width), nn.LayerNorm(width)
        )
        self.pool = nn.Linear(width, 1, bias=False)
        self.norm = nn.LayerNorm(width)
        if variant != "ms_current":
            self.lag = nn.Parameter(torch.randn(10, width) * 0.1)
            self.query = nn.Linear(2 * width, width)
            self.retrieval = nn.MultiheadAttention(width, 4, batch_first=True)
            self.change = nn.Sequential(nn.Linear(width, width, bias=False), nn.GELU())
            if variant == "ms_graph":
                self.gate = nn.Sequential(
                    nn.Linear(4 * width, width), nn.GELU(), nn.Linear(width, 3 * width)
                )

    def forward(self, x, valid, behavior):
        if self.variant == "ms_current":
            x = x[:, -1:]
        n, t = x.shape[:2]
        nodes = self.graph(self.project(x.reshape(-1, 6, 5)) + self.region)
        g = (nodes * self.pool(nodes).softmax(dim=1)).sum(1).reshape(n, t, -1)
        current = g[:, -1]
        if self.variant == "ms_current":
            return self.norm(current)

        # Only earlier windows enter memory. A single shared attention module
        # makes the two retrievals differ solely in the accessible history.
        query = self.query(torch.cat([current, behavior], dim=-1))[:, None]
        history = g[:, :-1]
        deltas = []
        for span in (3, 10):
            values = history[:, -span:]
            keys = values + self.lag[-span:]
            context = self.retrieval(
                query,
                keys,
                values,
                key_padding_mask=~valid[:, -span - 1 : -1],
                need_weights=False,
            )[0][:, 0]
            deltas.append(self.change(current - context))
        paths = torch.stack([current, *deltas], dim=1)
        if self.variant == "ms_graph":
            logits = self.gate(torch.cat([behavior, current, *deltas], dim=-1))
            mixed = (paths * logits.reshape_as(paths).softmax(dim=1)).sum(dim=1)
        else:
            mixed = paths.mean(dim=1)
        return self.norm(mixed)
