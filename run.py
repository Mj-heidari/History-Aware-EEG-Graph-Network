"""Development entry point for VS Code."""

from pathlib import Path
import json
import platform
from importlib.metadata import version
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from hbn_io import dataset, digest
from rt_pipeline import crossfit_behavior, REGIONS
from models import MODELS, Residual, train, predict
from report import report, spectral_summary
from objectives import RANK_WEIGHT, TEMPERATURE

ROOT = Path(r"D:\EEG_Dataset\HBN_100Hz")
OUTPUT = Path(__file__).resolve().parent / "outputs"
SEEDS = (2026, 2027, 2028)
EPOCHS = 60
MIN_TRIALS = 10
MIN_R9_SUBJECTS = 30
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def signature():
    return dict(
        code={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        python=platform.python_version(),
        packages={
            n: version(n)
            for n in [
                "numpy",
                "pandas",
                "torch",
                "scipy",
                "scikit-learn",
                "mne",
                "matplotlib",
                "joblib",
            ]
        },
    )


def execute(locked=False):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    # Keep learned real-valued edge biases on the same attention path at evaluation.
    torch.backends.mha.set_fastpath_enabled(False)
    dev = OUTPUT / "development"
    out = OUTPUT / "locked_R9" if locked else dev
    freeze = dev / "freeze.json"
    lock = OUTPUT / "locked_R9" / "started.json"
    if (lock.parent / "complete.json").exists() or (lock.exists() and not locked):
        raise FileExistsError("R9 evaluation already started. See outputs/locked_R9.")
    out.mkdir(parents=True, exist_ok=True)
    blocked, hashes = [], []
    if locked:
        cfg = json.loads(freeze.read_text())
        if cfg["signature"] != signature() or any(
            digest(dev / k) != v for k, v in cfg["files"].items()
        ):
            raise RuntimeError(
                "Code, environment or checkpoints changed since development."
            )
        blocked, hashes = cfg["subjects"], cfg["hashes"]
    else:
        freeze.unlink(missing_ok=True)
    print("Device", DEVICE, "Output", out, flush=True)
    (meta, x, mask, b), audit = dataset(
        ROOT, out, ("R9",) if locked else ("R4", "R5", "R7"), blocked, hashes
    )
    # Forecast only after a within-run personal reference exists.
    keep = mask.sum(1) > 1
    counts = meta.loc[keep].subject.value_counts()
    keep &= meta.subject.isin(counts[counts >= MIN_TRIALS].index).to_numpy()
    meta = meta.loc[keep].reset_index(drop=True)
    x, mask, b = x[keep], mask[keep], b[keep]
    if not mask[:, -2:].all() or not np.isfinite(b).all():
        raise ValueError(
            "Current EEG, previous EEG and finite behavioral inputs required"
        )
    if meta.groupby("subject").release.nunique().max() > 1:
        raise ValueError("Participant appears in multiple releases")
    groups = meta.subject.to_numpy()
    y = np.log(meta.rt.to_numpy())
    if locked:
        if len(set(groups)) < MIN_R9_SUBJECTS:
            raise ValueError("Insufficient R9 participants after eligibility checks")
        receipt = dict(freeze=digest(freeze), audit=digest(out / "recordings.csv"))
        if lock.exists():
            if json.loads(lock.read_text()) != receipt:
                raise RuntimeError("R9 inputs changed during interrupted evaluation")
        else:
            with lock.open("x") as f:
                json.dump(receipt, f, indent=2)
        test = np.arange(len(y))
        ridge, bs, es, boost, trees = joblib.load(dev / "baselines.joblib")
        base = ridge.predict(bs.transform(b))
    else:
        if len(set(groups)) < 6 or meta.release.nunique() != 3:
            raise ValueError("Insufficient development data")
        fit, test = next(
            GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=2026).split(
                b, groups=groups
            )
        )
        oof, bs, ridge = crossfit_behavior(b[fit], y[fit], groups[fit])
        base = ridge.predict(bs.transform(b))
        base[fit] = oof
        meta.assign(
            split=np.where(np.isin(np.arange(len(y)), fit), "train", "validation"),
            offset=base,
        ).to_csv(dev / "split.csv", index=False)
        es = StandardScaler().fit(x[fit, -1].reshape(-1, 5))
        boost = HistGradientBoostingRegressor(
            max_iter=150,
            max_leaf_nodes=15,
            l2_regularization=10,
            early_stopping=False,
            random_state=2026,
        ).fit(b[fit], y[fit])
        trees = ExtraTreesRegressor(
            n_estimators=200, min_samples_leaf=15, n_jobs=4, random_state=2026
        ).fit(b[fit], y[fit])
        joblib.dump((ridge, bs, es, boost, trees), dev / "baselines.joblib", compress=3)
    x = es.transform(x.reshape(-1, 5)).reshape(x.shape)
    x[~mask] = 0
    data = [
        torch.as_tensor(a, device=DEVICE)
        for a in (x.astype("float32"), mask, bs.transform(b).astype("float32"))
    ]
    ids = torch.as_tensor(test, device=DEVICE)
    preds = dict(
        median=b[test, 0],
        ridge=base[test],
        boosted=boost.predict(b[test]),
        extra_trees=trees.predict(b[test]),
    )
    variances, curves, seed_metrics = {}, [], []
    weights = (
        1
        / meta.subject.iloc[test].map(meta.subject.iloc[test].value_counts()).to_numpy()
    )
    parameters = {}
    if not locked:
        runs = meta.groupby(["release", "subject", "run"]).ngroup().to_numpy()
        ranking = (
            torch.as_tensor(runs, device=DEVICE),
            torch.as_tensor(base - b[:, 0], dtype=torch.float32, device=DEVICE),
            torch.as_tensor(y - b[:, 0], dtype=torch.float32, device=DEVICE),
        )
    attention = []
    for name in MODELS:
        means, vars_ = [], []
        for seed in SEEDS:
            path = dev / f"{name}_{seed}.pt"
            if not locked:
                curves.extend(
                    train(
                        name,
                        seed,
                        data,
                        torch.as_tensor(fit, device=DEVICE),
                        ids,
                        torch.as_tensor(y - base, dtype=torch.float32, device=DEVICE),
                        weights,
                        EPOCHS,
                        path,
                        ranking,
                    )
                )
            model = Residual(name).to(DEVICE)
            model.load_state_dict(
                torch.load(path, map_location=DEVICE, weights_only=True)
            )
            parameters[name] = sum(p.numel() for p in model.parameters())
            result = predict(model, data, ids)
            if name == "ms_spectral_rank":
                with torch.no_grad():
                    attention.append(
                        torch.cat(
                            [model.eeg.spectral(data[0][i, -1]) for i in ids.split(256)]
                        )
                        .cpu()
                        .numpy()
                    )
            means.append(base[test] + result[:, 0])
            vars_.append(np.exp(result[:, 1].clip(-7, 2)))
            seed_metrics.append(
                [name, seed, np.average(abs(y[test] - means[-1]), weights=weights)]
            )
        preds[name] = np.mean(means, 0)
        variances[name] = np.mean(vars_, 0) + np.var(means, 0)
    pd.DataFrame(seed_metrics, columns=["model", "seed", "macro_mae"]).to_csv(
        out / "seeds.csv", index=False
    )
    pd.Series(parameters, name="parameters").rename_axis("model").to_csv(
        out / "parameters.csv"
    )
    spectral_summary(np.mean(attention, axis=0), groups[test], list(REGIONS), out)
    report(meta.iloc[test], preds, variances, out)
    if not locked:
        pd.DataFrame(
            curves, columns=["model", "seed", "epoch", "validation_macro_mae"]
        ).to_csv(dev / "learning_curves.csv", index=False)
        files = [
            dev / "baselines.joblib",
            dev / "split.csv",
            dev / "recordings.csv",
            *(dev / f"{m}_{s}.pt" for m in MODELS for s in SEEDS),
        ]
        cfg = dict(
            signature=signature(),
            proposed="ms_spectral_rank",
            rank_weight=RANK_WEIGHT,
            temperature=TEMPERATURE,
            original_primary="graph_change",
            models=MODELS,
            files={p.name: digest(p) for p in files},
            subjects=sorted(set(audit.subject)),
            hashes=audit.eeg_hash.dropna().tolist(),
            regions=REGIONS,
            seeds=SEEDS,
        )
        freeze.write_text(json.dumps(cfg, indent=2))
    else:
        (out / "complete.json").write_text(json.dumps(receipt))
    print("Finished", out)


if __name__ == "__main__":
    execute()
