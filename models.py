"""Neural corrections to a common behavioral offset."""

import torch
from torch import nn
import numpy as np
from sequence_models import SEQUENCE_MODELS
from multiscale import MultiScaleGraph
from objectives import RANK_WEIGHT, pair_loss

MODELS = (
    "behavior",
    "flat_mlp",
    "gru",
    "graph_current",
    "graph_history",
    "graph_change",
    "ms_current",
    "ms_uniform",
    "ms_graph",
    "behavior_rank",
    "ms_spectral",
    "ms_rank",
    "ms_spectral_rank",
    *SEQUENCE_MODELS,
)
D = 32


class Residual(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in MODELS:
            raise ValueError(kind)
        self.kind = kind
        self.beh = nn.Sequential(nn.Linear(8, D), nn.GELU(), nn.Linear(D, D))
        self.head = nn.Sequential(
            nn.Linear(2 * D, D), nn.GELU(), nn.Dropout(0.15), nn.Linear(D, 2)
        )
        if kind in SEQUENCE_MODELS:
            self.sequence = SEQUENCE_MODELS[kind](D)
        elif kind.startswith("ms_"):
            self.eeg = MultiScaleGraph(kind, D)
        elif kind == "flat_mlp":
            self.flat = nn.Sequential(nn.Linear(30, 64), nn.GELU(), nn.Linear(64, D))
        elif kind == "gru":
            self.cell = nn.GRUCell(30, D)
        elif kind.startswith("graph"):
            self.node = nn.Linear(5, D)
            self.region = nn.Parameter(torch.randn(6, D) * 0.1)
            self.edges = nn.Parameter(torch.zeros(6, 6))
            self.graph = nn.TransformerEncoderLayer(
                D, 4, 64, 0.1, "gelu", batch_first=True, norm_first=True
            )
            self.lag = nn.Parameter(torch.randn(11, D) * 0.1)
            self.time = nn.MultiheadAttention(D, 4, batch_first=True)
            self.norm = nn.LayerNorm(D)
            if kind == "graph_change":
                self.gate = nn.Linear(2 * D, D)

    def forward(self, x, valid, b):
        h = self.beh(b)
        z = torch.zeros_like(h)
        if self.kind in SEQUENCE_MODELS:
            z = self.sequence(x, valid)
        elif self.kind.startswith("ms_"):
            z = self.eeg(x, valid, h)
        elif self.kind == "flat_mlp":
            z = self.flat(x[:, -1].flatten(1))
        elif self.kind == "gru":
            for j in range(x.size(1)):
                z = torch.where(valid[:, j, None], self.cell(x[:, j].flatten(1), z), z)
        elif self.kind.startswith("graph"):
            if self.kind == "graph_current":
                x, valid = x[:, -1:], valid[:, -1:]
            n, t = x.shape[:2]
            nodes = self.node(x.reshape(-1, 6, 5)) + self.region
            # A learned directed edge bias is shared across heads and windows.
            g = self.graph(nodes, src_mask=self.edges).mean(1).reshape(n, t, D)
            tokens = g + self.lag[-t:]
            context = self.time(
                tokens[:, -1:],
                tokens,
                tokens,
                key_padding_mask=~valid,
                need_weights=False,
            )[0][:, 0]
            z = g[:, -1] + context
            if self.kind == "graph_change":
                mask = valid[:, :-1, None]
                count = mask.sum(1)
                past = (g[:, :-1] * mask).sum(1) / count.clamp_min(1)
                change = (g[:, -1] - past) * (count > 0)
                z = z + change * torch.sigmoid(self.gate(torch.cat([h, change], 1)))
            z = self.norm(z)
        return self.head(torch.cat([h, z], 1))


def predict(model, data, ids):
    model.eval()
    with torch.no_grad():
        return (
            torch.cat([model(*(v[idx] for v in data)) for idx in ids.split(256)])
            .cpu()
            .numpy()
        )


def train(
    kind, seed, data, train_ids, val_ids, residual, weights, epochs, path, ranking
):
    torch.manual_seed(seed)
    model = Residual(kind).to(residual.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    best = float("inf")
    curve = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = train_ids[torch.randperm(len(train_ids), device=train_ids.device)]
        for idx in order.split(128):
            mu, lv = model(*(v[idx] for v in data)).unbind(1)
            lv = lv.clamp(-7, 2)
            loss = ((residual[idx] - mu).square() * torch.exp(-lv) + lv).mean() / 2
            if kind.endswith("_rank"):
                runs, offset_deviation, true_deviation = ranking
                loss = loss + RANK_WEIGHT * pair_loss(
                    offset_deviation[idx] + mu, true_deviation[idx], runs[idx]
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        err = predict(model, data, val_ids)[:, 0] - residual[val_ids].cpu().numpy()
        score = np.average(abs(err), weights=weights)
        if not np.isfinite(score):
            raise FloatingPointError(
                f"Nonfinite validation score in {kind} epoch {epoch}"
            )
        curve.append((kind, seed, epoch, score))
        if score < best - 1e-6:
            best, chosen = score, epoch
            torch.save(model.state_dict(), path)
        elif epoch - chosen >= 10:
            break
    print(
        kind, seed, "best epoch", chosen, "validation MAE", round(best, 5), flush=True
    )
    return curve
