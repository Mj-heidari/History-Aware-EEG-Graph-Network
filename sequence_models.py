"""Non-graph sequence encoders adapted for short, left-padded trial histories."""

import torch
from torch import nn
from torch.nn import functional as F


def encoder(width):
    return nn.Sequential(
        nn.TransformerEncoderLayer(
            width, 4, 2 * width, 0.1, "gelu", batch_first=True, norm_first=True
        ),
        nn.LayerNorm(width),
    )


class VariableTransformer(nn.Module):
    """iTransformer adaptation. Each regional spectral trajectory is one token."""

    def __init__(self, width):
        super().__init__()
        self.embedding = nn.Linear(22, width)
        self.identity = nn.Parameter(0.1 * torch.randn(30, width))
        self.mix = encoder(width)
        self.pool = nn.Linear(width, 1, bias=False)

    def forward(self, x, valid):
        series = x.flatten(2).transpose(1, 2)
        mask = valid[:, None].expand_as(series)
        token = torch.cat((series.masked_fill(~mask, 0), mask.to(x.dtype)), dim=-1)
        z = self.mix(self.embedding(token) + self.identity)
        return (z * self.pool(z).softmax(dim=1)).sum(dim=1)


class PatchTransformer(nn.Module):
    """Shared channel-independent patch attention followed by a scalar-task readout."""

    def __init__(self, width):
        super().__init__()
        self.embed = nn.Linear(6, 16)
        self.pos = nn.Parameter(0.1 * torch.randn(5, 16))
        self.block = nn.TransformerEncoderLayer(
            16, 4, 32, 0.1, "gelu", batch_first=True, norm_first=True
        )
        self.readout = nn.Sequential(nn.Linear(30 * 16, width), nn.LayerNorm(width))

    def forward(self, x, valid):
        series = x.flatten(2).transpose(1, 2)
        mask = valid[:, None].expand_as(series).unfold(-1, 3, 2)
        values = series.unfold(-1, 3, 2).masked_fill(~mask, 0)
        patches = torch.cat((values, mask.to(x.dtype)), dim=-1)
        tokens = self.embed(patches.reshape(-1, 5, 6)) + self.pos
        hidden = self.block(tokens, src_key_padding_mask=~mask.any(-1).reshape(-1, 5))
        return self.readout(hidden[:, -1].reshape(x.shape[0], -1))


class SelectiveMemory(nn.Module):
    """Selective diagonal state space with an exact piecewise-constant update.

    The small recurrent scan runs in standard PyTorch on CPU or CUDA.
    Inspired by Mamba's input-dependent selection. No custom kernels required.
    """

    def __init__(self, width, states=8):
        super().__init__()
        self.width = width
        self.states = states
        self.project = nn.Linear(30, 2 * width)
        self.local = nn.Conv1d(width, width, 3, padding=2, groups=width)
        self.select = nn.Linear(width, width + 2 * states)
        self.log_rate = nn.Parameter(
            torch.arange(1, states + 1).float().log().repeat(width, 1)
        )
        self.skip = nn.Parameter(torch.ones(width))
        self.out = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width))

    def forward(self, x, valid):
        u, gate = self.project(x.flatten(2)).chunk(2, dim=-1)
        u = u.masked_fill(~valid[..., None], 0)
        u = F.silu(self.local(u.transpose(1, 2))[:, :, : u.size(1)].transpose(1, 2))
        dt, write, read = self.select(u).split(
            [self.width, self.states, self.states], dim=-1
        )
        rate = self.log_rate.clamp(-6, 6).exp()
        exponent = -F.softplus(dt)[..., None] * rate
        decay = exponent.exp()
        drive = (-torch.expm1(exponent) / rate) * write[:, :, None, :] * u[..., None]
        state = torch.zeros_like(drive[:, 0])
        for i in range(u.size(1)):
            state = torch.where(
                valid[:, i, None, None], decay[:, i] * state + drive[:, i], state
            )
        final = (state * read[:, -1, None, :]).sum(-1) + self.skip * u[:, -1]
        return self.out(final * F.silu(gate[:, -1]))


SEQUENCE_MODELS = {
    "inverted_rank": VariableTransformer,
    "patch_rank": PatchTransformer,
    "selective_rank": SelectiveMemory,
}
