"""Compact raw-EEG encoders, sharing the same behavioral correction head."""

import torch
from torch import nn
from torch.nn import functional as F
from settings import CHANNELS as C, MODELS

D = 32


class SelectiveScan(nn.Module):
    """Stable diagonal state update with input-conditioned carry and read gates."""

    def __init__(self):
        super().__init__()
        self.gates = nn.Linear(D, 3 * D)
        self.rate = nn.Parameter(torch.linspace(-2, 1, D))
        self.norm = nn.LayerNorm(D)

    def forward(self, tokens):
        x, step, read = self.gates(tokens).chunk(3, -1)
        keep = torch.exp(-F.softplus(step) * F.softplus(self.rate))
        state = torch.zeros_like(x[:, 0])
        sequence = []
        for j in range(tokens.size(1)):
            state = keep[:, j] * state + (1 - keep[:, j]) * x[:, j]
            sequence.append(state)
        return self.norm(tokens + torch.stack(sequence, 1) * read.sigmoid())


class GraphEncoder(nn.Module):
    def __init__(self, static=False):
        super().__init__()
        self.static = static
        self.filters = nn.ModuleList(
            nn.Conv2d(1, 8, (1, k), stride=(1, 5), padding=(0, k // 2), bias=False)
            for k in (5, 15, 35)
        )
        self.time = nn.Sequential(
            nn.BatchNorm2d(24), nn.GELU(), nn.AvgPool2d((1, 5)), nn.Conv2d(24, D, 1)
        )
        self.identity = nn.Parameter(torch.randn(C, D) * 0.12)
        self.links = nn.MultiheadAttention(D, 4, batch_first=True, dropout=0.1)
        self.norm = nn.LayerNorm(D)
        self.weight = nn.Linear(D, 1)
        self.scan = SelectiveScan()
        self.pool = nn.Linear(D, 1)

    def forward(self, x):
        missing = x.abs().sum(-1) == 0
        # A fully blank trial is only possible during synthetic interventions.
        missing = missing & (~missing).any(1, keepdim=True)
        a = self.time(
            torch.cat([conv(x[:, None]) for conv in self.filters], 1)
        ).permute(0, 2, 3, 1)
        nodes = a.mean(2) + self.identity
        q = self.identity.expand(len(x), -1, -1) if self.static else nodes
        exchanged = self.links(
            q, q, nodes, key_padding_mask=missing, need_weights=False
        )[0]
        context = self.norm(nodes + exchanged)
        weights = self.weight(context).masked_fill(missing[..., None], -1e4).softmax(1)
        tokens = ((a + context[:, :, None, :]) * weights[:, :, None, :]).sum(1)
        h = self.scan(tokens)
        return (h * self.pool(h).softmax(1)).sum(1)


class Compact(nn.Module):
    """EEGNet-style temporal, depthwise spatial and separable temporal convolutions."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 8, (1, 51), padding=(0, 25), bias=False),
            nn.BatchNorm2d(8),
            nn.Conv2d(8, 16, (C, 1), groups=8, bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(0.25),
            nn.Conv2d(16, 16, (1, 15), groups=16, padding=(0, 7), bias=False),
            nn.Conv2d(16, D, 1, bias=False),
            nn.BatchNorm2d(D),
            nn.ELU(),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x):
        return self.body(x[:, None]).flatten(1)


class Shallow(nn.Module):
    def __init__(self):
        super().__init__()
        self.filters = nn.Sequential(
            nn.Conv2d(1, 16, (1, 25), stride=(1, 3)),
            nn.Conv2d(16, D, (C, 1), bias=False),
            nn.BatchNorm2d(D),
        )
        self.read = nn.Linear(4 * D, D)

    def forward(self, x):
        features = self.filters(x[:, None]).square()
        return self.read(
            F.adaptive_avg_pool2d(features, (1, 4)).clamp_min(1e-6).log().flatten(1)
        )


class Temporal(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.stem = nn.Sequential(
            nn.Conv1d(C, D, 1),
            nn.BatchNorm1d(D),
            nn.GELU(),
            nn.Conv1d(D, D, 15, stride=5, padding=7),
            nn.AvgPool1d(2),
        )
        if kind == "conformer":
            self.pos = nn.Parameter(0.05 * torch.randn(1, 25, D))
            self.mix = nn.TransformerEncoderLayer(
                D, 4, 64, 0.1, "gelu", batch_first=True, norm_first=True
            )
        elif kind == "selective":
            self.mix = SelectiveScan()
        else:
            self.blocks = nn.ModuleList(
                nn.Sequential(
                    nn.Conv1d(D, D, 3, padding=d, dilation=d),
                    nn.BatchNorm1d(D),
                    nn.GELU(),
                    nn.Dropout(0.1),
                )
                for d in (1, 2, 4, 8)
            )

    def forward(self, x):
        v = self.stem(x)
        if self.kind == "tcn":
            for block in self.blocks:
                v = v + block(v)
            return v.mean(-1)
        h = v.transpose(1, 2)
        if self.kind == "conformer":
            h = h + self.pos[:, : h.shape[1]]
        return self.mix(h).mean(1)


class Forecast(nn.Module):
    def __init__(self, kind, n_features):
        super().__init__()
        if kind not in MODELS:
            raise ValueError(kind)
        self.kind = kind
        self.beh = nn.Sequential(nn.Linear(n_features, D), nn.GELU(), nn.Linear(D, D))
        self.head = nn.Sequential(
            nn.Linear(D * 2, D), nn.GELU(), nn.Dropout(0.2), nn.Linear(D, 2)
        )
        nn.init.normal_(self.head[-1].weight, std=0.01)
        nn.init.zeros_(self.head[-1].bias)
        if kind.startswith("graph"):
            self.encoder = GraphEncoder(static=kind == "graph_static")
        elif kind == "eegnet":
            self.encoder = Compact()
        elif kind == "shallow":
            self.encoder = Shallow()
        elif kind != "behavior":
            self.encoder = Temporal(kind)

    def forward(self, x, b):
        h = self.beh(b)
        g = torch.zeros_like(h) if self.kind == "behavior" else self.encoder(x)
        return self.head(torch.cat([h, g], 1))
