"""Outer-test labels are never supplied to training, pretraining or threshold selection."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from settings import BATCH, EPOCHS, PRETRAIN
from models import Forecast, D

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def batch(x, ids):
    return torch.as_tensor(x[ids], device=DEVICE, dtype=torch.float32)


def batches(ids, shuffle=None):
    if shuffle is not None:
        ids = shuffle.permutation(ids)
    for start in range(0, len(ids), BATCH):
        yield ids[start : start + BATCH]


def proxy(x):
    """Five unlabeled full-window log powers averaged over electrodes."""
    freq = torch.fft.rfftfreq(x.size(-1), d=0.01, device=x.device)
    power = torch.fft.rfft(x, norm="ortho").abs().square().mean(1)
    return torch.stack(
        [
            power[:, (freq >= a) & (freq < b)].mean(-1).clamp_min(1e-6).log()
            for a, b in [(4, 8), (8, 13), (13, 30), (19, 21.1), (24, 26.1)]
        ],
        1,
    )


def pretrain(encoder, x, ids, seed):
    head = nn.Linear(D, 5).to(DEVICE)
    opt = torch.optim.AdamW(
        list(encoder.parameters()) + list(head.parameters()), lr=0.001
    )
    rng = np.random.default_rng(seed)
    encoder.train()
    for _ in range(PRETRAIN):
        for i in batches(ids, rng):
            u = batch(x, i)
            target = proxy(u)
            mask = torch.rand(len(i), u.size(1), 1, device=DEVICE) < 0.15
            time = torch.rand(len(i), 1, 10, device=DEVICE) < 0.2
            view = u.masked_fill(mask | time.repeat_interleave(u.size(2) // 10, 2), 0)
            opt.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(head(encoder(view)), target)
            loss.backward()
            nn.utils.clip_grad_norm_(encoder.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()


@torch.no_grad()
def predict(net, x, b, base, ids):
    net.eval()
    return (
        np.vstack(
            [
                net(None if net.kind == "behavior" else batch(x, i), b[i]).cpu().numpy()
                for i in batches(ids)
            ]
        )
        + base[ids]
    )


def attribution(net, x, b, ids):
    """Mean absolute gradient times input for both outputs. No labels used."""
    net.eval()
    ids = np.random.default_rng(2026).choice(ids, min(len(ids), 384), replace=False)
    result = []
    for i in batches(ids):
        u = batch(x, i).requires_grad_(True)
        y = net(u, b[i])
        parts = []
        for k in range(2):
            grad = torch.autograd.grad(y[:, k].sum(), u, retain_graph=k == 0)[0]
            parts.append((grad * u).detach().abs().sum(0).cpu().numpy())
        result.append(parts)
    return np.asarray(result).sum(0) / len(ids)


def fit(
    kind,
    seed,
    x,
    features,
    base,
    target,
    fit_ids,
    val_ids,
    test_ids,
    weights,
    path,
    previous,
):
    torch.manual_seed(seed)
    net = Forecast(kind, features.shape[1]).to(DEVICE)
    b = torch.as_tensor(features, dtype=torch.float32, device=DEVICE)
    if kind in ("graph_ssl", "graph_static"):
        pretrain(net.encoder, x, fit_ids, seed)
    torch.manual_seed(seed + 100)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0006, weight_decay=0.005)
    rng = np.random.default_rng(seed)
    history = []
    best = float("inf")
    saved = None
    for epoch in range(1, EPOCHS + 1):
        net.train()
        for i in batches(fit_ids, rng):
            opt.zero_grad(set_to_none=True)
            y = net(None if kind == "behavior" else batch(x, i), b[i]) + batch(base, i)
            t = batch(target, i)
            w = batch(weights, i)
            reg = F.smooth_l1_loss(y[:, 0], t[:, 0], beta=0.025, reduction="none")
            use = torch.isfinite(t[:, 1])
            cls = F.binary_cross_entropy_with_logits(
                y[:, 1], torch.nan_to_num(t[:, 1]), reduction="none"
            )
            loss = (reg * w).mean() + 0.12 * (cls * w * use).sum() / (
                w * use
            ).sum().clamp_min(1.0)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        v = predict(net, x, b, base, val_ids)
        score = np.average(abs(v[:, 0] - target[val_ids, 0]), weights=weights[val_ids])
        if not np.isfinite(score):
            raise ValueError("Nonfinite validation MAE")
        history.append(score)
        print(f"{kind} {seed} epoch {epoch}: inner log MAE {score:.6f}", flush=True)
        if score < best - 1e-6:
            best = score
            best_epoch = epoch
            saved = {
                k: value.detach().cpu().clone() for k, value in net.state_dict().items()
            }
        elif epoch - best_epoch >= 4:
            break
    net.load_state_dict(saved)
    torch.save(saved, path.with_suffix(".pt"))
    result = dict(
        val=predict(net, x, b, base, val_ids),
        test=predict(net, x, b, base, test_ids),
        curve=history,
        epoch=best_epoch,
    )
    if kind == "graph_ssl":
        # Reuse the fitted head with past EEG only. Current behavioral covariates
        # and both offsets stay fixed. No replacement crosses a run boundary.
        lagged = np.full((len(test_ids), 2), np.nan)
        usable = np.flatnonzero(previous[test_ids] >= 0)
        net.eval()
        with torch.no_grad():
            for j in batches(usable):
                ids = test_ids[j]
                lagged[j] = (
                    net(batch(x, previous[ids]), b[ids]).cpu().numpy() + base[ids]
                )
        result["previous"] = lagged
        result["saliency"] = attribution(net, x, b, test_ids)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, **result)
    tmp.replace(path)
