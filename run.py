"""V6 participant-disjoint development study. No R9 access."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
import json, sys, hashlib, zipfile
from importlib.metadata import version
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from events import digest
from settings import HERE, OUT, ROOT, RELEASES, MODELS, SEEDS
from raw_data import prepare
from baseline import apply_pair, crossfit, cutoff
from train import fit, DEVICE
from metrics import export
from figures import plots
from diagnostics import evaluate


def fold(f, b, x, r, out):
    dst = out / r
    dst.mkdir(exist_ok=True)
    test = np.flatnonzero(f.release.values == r)
    dev = np.flatnonzero(f.release.values != r)
    a, v = next(
        GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=2026).split(
            dev, groups=f.subject.values[dev]
        )
    )
    train, valid = dev[a], dev[v]
    people = f.subject.values
    if (
        len(set(people[train])) < 5
        or set(people[test]) & set(people[dev])
        or set(people[train]) & set(people[valid])
    ):
        raise ValueError("Participant split is invalid")
    split = f[["release", "subject", "run", "onset"]].copy()
    split["role"] = "train"
    split.loc[valid, "role"] = "inner"
    split.loc[test, "role"] = "evaluation"
    split.to_csv(dst / "split.csv", index=False)
    target = np.column_stack([np.log(f.rt), f.slow])
    target[test] = np.nan
    oof, pair = crossfit(b[train], target[train, 0], target[train, 1], people[train])
    base = apply_pair(pair, b)
    base[train] = oof
    raw = np.column_stack([b, base])
    scaler = StandardScaler().fit(raw[train])
    features = scaler.transform(raw).clip(-6, 6)
    joblib.dump((scaler, pair), dst / "behavior.joblib", compress=3)
    weights = np.ones(len(f))
    for ids in (train, valid):
        counts = f.subject.iloc[ids].value_counts()
        weights[ids] = len(ids) / len(counts) / f.subject.iloc[ids].map(counts).values
    previous = f.groupby(["release", "subject", "run"]).onset.shift(1)
    previous = np.where(previous.isna(), -1, np.arange(len(f)) - 1)
    if not np.isin(previous[test][previous[test] >= 0], test).all():
        raise ValueError("Invalid trial order")
    outputs = []
    curves = []

    def record(name, val, pred):
        threshold = cutoff(target[valid, 1], val[:, 1])
        frame = f.iloc[test].copy()
        frame["model"] = name
        frame["predicted_log_rt"] = pred[:, 0]
        frame["score"] = pred[:, 1]
        frame["cutoff"] = threshold
        outputs.append(frame)

    record("tree", base[valid], base[test])
    for name in MODELS:
        vals = []
        tests = []
        attrs = []
        lagged = []
        for seed in SEEDS:
            path = dst / f"{name}_{seed}.npz"
            if not (path.exists() and path.with_suffix(".pt").exists()):
                fit(
                    name,
                    seed,
                    x,
                    features,
                    base,
                    target,
                    train,
                    valid,
                    test,
                    weights,
                    path,
                    previous,
                )
            with np.load(path, allow_pickle=False) as z:
                vals.append(z["val"])
                tests.append(z["test"])
                curves.extend(
                    [
                        [r, name, seed, i + 1, loss, i + 1 == int(z["epoch"])]
                        for i, loss in enumerate(z["curve"])
                    ]
                )
                if "saliency" in z:
                    attrs.append(z["saliency"])
                    lagged.append(z["previous"])
        record(name, np.mean(vals, axis=0), np.mean(tests, axis=0))
        if attrs:
            outputs[-1]["prev_prediction"] = np.mean(lagged, axis=0)[:, 0]
            np.save(dst / "attribution.npy", np.mean(attrs, axis=0))
    return pd.concat(outputs, ignore_index=True), curves


def execute():
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.backends.mha.set_fastpath_enabled(False)
    OUT.mkdir(exist_ok=True, parents=True)
    if (OUT / "V6_results.zip").exists():
        (OUT / "V6_results.zip").replace(OUT / "V6_previous.zip")
    print("Device", DEVICE, "Root", ROOT, flush=True)
    f, b, x = prepare(ROOT, OUT)
    config = dict(
        code={p.name: digest(p) for p in HERE.glob("*.py")},
        data=digest(OUT / "recordings.csv"),
        features=list(b.columns),
        seeds=SEEDS,
        models=MODELS,
        python=sys.version,
        device=DEVICE,
        packages={
            k: version(k)
            for k in ["numpy", "pandas", "scikit-learn", "torch", "mne", "scipy"]
        },
    )
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    out = OUT / key
    out.mkdir(exist_ok=True)
    print("Experiment", out, flush=True)
    (out / "settings.json").write_text(json.dumps(config, indent=2))
    parts = []
    curves = []
    for r in RELEASES:
        print("Evaluation release", r, flush=True)
        part, values = fold(f, b.to_numpy(), x, r, out)
        parts.append(part)
        curves.extend(values)
    frame = pd.concat(parts, ignore_index=True)
    frame["subject"] = frame.subject.map(
        {key: f"P{i:04d}" for i, key in enumerate(sorted(f.subject.unique()), 1)}
    )
    audit = pd.read_csv(OUT / "recordings.csv")
    audit.groupby(["release", "status"]).size().rename("runs").to_csv(
        out / "recording_counts.csv"
    )
    pd.DataFrame(
        curves, columns=["release", "model", "seed", "epoch", "inner_mae", "selected"]
    ).to_csv(out / "curves.csv", index=False)
    export(frame, out)
    evaluate(frame, out)
    plots(out)
    with zipfile.ZipFile(OUT / "V6_results.tmp", "w", zipfile.ZIP_DEFLATED) as z:
        for path in out.iterdir():
            if path.is_file():
                z.write(path, path.name)
        for r in RELEASES:
            for path in (out / r).glob("*"):
                if path.suffix in (".npz", ".npy"):
                    z.write(path, path.relative_to(out))
    (OUT / "V6_results.tmp").replace(OUT / "V6_results.zip")
    print("Finished", OUT / "V6_results.zip")


if __name__ == "__main__":
    execute()
