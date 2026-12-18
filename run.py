"""Exploratory leave-one-release-out evaluation on the three development releases."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from hbn_io import dataset, digest
from baseline import offsets, tree
from network import VARIANTS, ResponseMemory
from history import history, memory
from results import summarize

ROOT = Path(r"D:\EEG_Dataset\HBN_100Hz")
HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "development"
RELEASES = ("R4", "R5", "R7")
SEEDS = (2026, 2027, 2028)
EPOCHS = 12
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def fit_network(name, seed, data, train, test, target, weights, path):
    torch.manual_seed(seed)
    net = ResponseMemory(name, data[2].shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0008, weight_decay=0.005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00008)
    loss_fn = torch.nn.SmoothL1Loss(beta=0.025, reduction="none")
    rng = torch.Generator().manual_seed(seed)
    for epoch in range(EPOCHS):
        net.train()
        order = train[torch.randperm(len(train), generator=rng).to(DEVICE)]
        for idx in order.split(128):
            opt.zero_grad(set_to_none=True)
            mu = net(*(a[idx] for a in data))
            loss = (weights[idx] * loss_fn(mu, target[idx])).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
        scheduler.step()
    torch.save(net.state_dict(), path)
    net.eval()
    with torch.no_grad():
        return (
            torch.cat([net(*(a[i] for a in data)) for i in test.split(256)])
            .cpu()
            .numpy()
        )


def fold(meta, x, valid, beh, past, median_column, release):
    dest = OUT / release
    dest.mkdir(exist_ok=True)
    test = np.flatnonzero(meta.release.to_numpy() == release)
    train = np.flatnonzero(meta.release.to_numpy() != release)
    groups = meta.subject.to_numpy()
    if not len(test) or set(groups[train]) & set(groups[test]):
        raise ValueError("Empty fold or participant overlap")
    y = np.log(meta.rt.to_numpy())
    oof, reg = offsets(beh[train], y[train], groups[train])
    base = reg.predict(beh)
    base[train] = oof
    squared = tree("squared_error").fit(beh[train], y[train])
    raw = np.column_stack([beh, base])
    bs = StandardScaler().fit(raw[train])
    es = StandardScaler().fit(x[train, -1].reshape(-1, 10))
    eeg = es.transform(x.reshape(-1, 10)).reshape(x.shape).clip(-6, 6)
    eeg[~valid] = 0
    data = [
        torch.as_tensor(v, dtype=d, device=DEVICE)
        for v, d in zip(
            (eeg, valid, bs.transform(raw).clip(-6, 6), past),
            (torch.float32, torch.bool, torch.float32, torch.float32),
        )
    ]
    joblib.dump((reg, squared, bs, es), dest / "estimators.joblib", compress=3)
    weights = np.zeros(len(y))
    counts = meta.subject.iloc[train].value_counts()
    weights[train] = (
        len(train) / len(counts) / meta.subject.iloc[train].map(counts).values
    )
    residual = np.zeros_like(y)
    residual[train] = y[train] - oof
    args = [
        torch.as_tensor(a, device=DEVICE)
        for a in (train, test, residual.astype("f"), weights.astype("f"))
    ]
    preds = dict(
        rolling=beh[test, median_column],
        squared_tree=squared.predict(beh[test]),
        median_tree=base[test],
    )
    seeds = {}
    for name in VARIANTS:
        values = []
        for seed in SEEDS:
            print(release, name, seed, flush=True)
            pred = base[test] + fit_network(
                name, seed, data, *args, dest / f"{name}_{seed}.pt"
            )
            seeds[f"{name}_{seed}"] = pred
            values.append(pred)
        preds[name] = np.mean(values, axis=0)
    frame = meta.iloc[test].reset_index(drop=True)
    pd.concat([frame, pd.DataFrame(seeds)], axis=1).to_csv(
        dest / "seed_predictions.csv", index=False
    )
    return pd.concat([frame, pd.DataFrame(preds)], axis=1)


def execute():
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.backends.mha.set_fastpath_enabled(False)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "complete.json").unlink(missing_ok=True)
    (meta, x, mask, _), audit = dataset(ROOT, OUT, RELEASES)
    beh = history(meta)
    past = memory(meta, mask)
    keep = mask[:, -2]
    counts = meta.subject[keep].value_counts()
    keep = keep & meta.subject.isin(counts[counts >= 10].index).values
    meta = meta.loc[keep].reset_index(drop=True)
    features = beh.loc[keep].to_numpy(dtype=float)
    if not np.isfinite(features).all() or "median_5" not in beh.columns:
        raise ValueError("Unexpected history feature layout")
    print(DEVICE, len(meta), meta.subject.nunique(), flush=True)
    export = dict(
        releases=RELEASES,
        seeds=SEEDS,
        epochs=EPOCHS,
        features=list(beh.columns),
        scripts={p.name: digest(p) for p in HERE.glob("*.py")},
        audit=digest(OUT / "recordings.csv"),
        torch=str(torch.__version__),
    )
    (OUT / "settings.json").write_text(json.dumps(export, indent=2))
    arr = (
        meta,
        x[keep],
        mask[keep],
        features,
        past[keep],
        beh.columns.get_loc("median_5"),
    )
    frames = [fold(*arr, release) for release in RELEASES]
    summarize(pd.concat(frames, ignore_index=True), OUT)
    (OUT / "complete.json").write_text(
        json.dumps(
            dict(
                metrics=digest(OUT / "metrics.csv"),
                settings=digest(OUT / "settings.json"),
            )
        )
    )
    print("Finished", OUT)


if __name__ == "__main__":
    execute()
