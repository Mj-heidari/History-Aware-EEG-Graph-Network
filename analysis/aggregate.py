"""Audit saved ensembles and quantify trial alignment without refitting."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
TABLES = (
    "metrics", "by_release", "paired", "classification_pairs",
    "within_person", "trial_alignment", "error_decomposition",
    "electrodes", "time", "recording_counts",
)
FIELDS = ["trials", "people", "delta", "low", "high", "improved", "dz"]


def read(archive, name):
    with archive.open(f"{name}.csv") as stream:
        return pd.read_csv(stream, float_precision="round_trip")


def verify(archive, frame, graph):
    settings = json.loads(archive.read("settings.json"))
    metrics = read(archive, "metrics").set_index("model")
    rows = []
    for model, reference in metrics.iterrows():
        data = frame.loc[frame.model == model].reset_index(drop=True)
        pd.testing.assert_frame_equal(data.iloc[:, :8], graph.iloc[:, :8])
        error = data.predicted_log_rt - np.log(data.rt)
        raw = 1000 * (np.exp(data.predicted_log_rt) - data.rt)
        eligible = data.dropna(subset=["slow"])
        observed = [
            error.abs().groupby(data.subject).mean().mean(),
            raw.abs().groupby(data.subject).mean().mean(),
            error.pow(2).groupby(data.subject).mean().pow(0.5).mean(),
            roc_auc_score(eligible.slow, eligible.score),
            average_precision_score(eligible.slow, eligible.score),
        ]
        names = ["mae", "mae_ms", "rmse", "auroc", "ap"]
        np.testing.assert_allclose(observed, reference[names].astype(float), atol=1e-8)
        if model == "tree":
            continue
        for release, fold in data.groupby("release"):
            current, previous = [], []
            for seed in settings["seeds"]:
                path = f"{release}/{model}_{seed}.npz"
                with archive.open(path) as stream, np.load(stream, allow_pickle=False) as saved:
                    current.append(saved["test"])
                    if model == "graph_ssl":
                        previous.append(saved["previous"])
                    loss = abs(current[-1][:, 0] - np.log(fold.rt))
                    mae = loss.groupby(fold.subject).mean().mean()
                    rows.append([model, release, seed, int(saved["epoch"]), mae])
            target = fold[["predicted_log_rt", "score"]]
            np.testing.assert_allclose(np.mean(current, axis=0), target, atol=1e-8)
            if previous:
                np.testing.assert_allclose(
                    np.mean(previous, axis=0)[:, 0], fold.prev_prediction, atol=1e-8
                )
    return pd.DataFrame(rows, columns=["model", "release", "seed", "epoch", "mae"])


def summarize(delta, subjects):
    values = delta.groupby(subjects).mean().to_numpy()
    rng = np.random.default_rng(2026)
    indices = rng.integers(len(values), size=(5000, len(values)))
    low, high = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
    return [
        len(delta), len(values), values.mean(), low, high,
        (values < 0).sum(), values.mean() / values.std(ddof=1),
    ]


def contrasts(graph, behavior):
    groups = graph.groupby(["release", "subject", "run"])
    if groups.onset.diff().dropna().le(0).any() or graph.groupby("subject").release.nunique().max() > 1:
        raise ValueError("Invalid trial order or repeated participant across releases")
    gap = groups.foreperiod.diff().abs()
    paired = graph.prev_prediction.notna()
    if not paired.equals(gap.notna()):
        raise ValueError("Previous-window predictions do not match run boundaries")
    subsets = {"All": graph.rt > 0}
    subsets.update({r: graph.release == r for r in sorted(graph.release.unique())})
    durations = {"long": graph.foreperiod >= 3, "short": graph.foreperiod < 3}
    effects, matched = [], []
    for unit, transform in [("log", lambda x: x), ("ms", lambda x: 1000 * np.exp(x))]:
        target = np.log(graph.rt) if unit == "log" else 1000 * graph.rt
        current = abs(transform(graph.predicted_log_rt) - target)
        prior = abs(transform(graph.prev_prediction) - target)
        base = abs(transform(behavior.predicted_log_rt) - target)
        for label, ref in [("behavior", base), ("previous", prior)]:
            delta = current - ref
            for name, mask in (subsets | durations).items():
                stats = summarize(delta[mask & ref.notna()], graph.subject)
                effects.append([label, name, unit, *stats])
            for tolerance in (0.01, 0.05, 0.10):
                for name, mask in subsets.items():
                    keep = mask & paired & gap.le(tolerance + 1e-8)
                    stats = summarize(delta[keep], graph.subject)
                    matched.append([tolerance, name, label, unit, *stats])
        for name, error in [("current_common", current), ("previous_common", prior)]:
            stats = summarize((error - base)[paired], graph.subject)
            effects.append(["behavior", name, unit, *stats])
    return (
        pd.DataFrame(effects, columns=["control", "subset", "unit", *FIELDS]),
        pd.DataFrame(matched, columns=["tolerance_s", "release", "reference", "unit", *FIELDS]),
    )


def sign_flip(graph, behavior):
    target = np.log(graph.rt)
    delta = abs(graph.predicted_log_rt - target) - abs(behavior.predicted_log_rt - target)
    values = delta.groupby(graph.subject).mean().to_numpy()
    rng = np.random.default_rng(422)
    extreme = 0
    for _ in range(100):
        signs = 2 * rng.integers(2, size=(1000, len(values))) - 1
        extreme += int((abs(signs @ values) >= abs(values.sum()) - 1e-12).sum())
    return pd.DataFrame([dict(draws=100000, extreme=extreme, p=(extreme + 1) / 100001)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=ROOT / "outputs/V6_results.zip")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        frame = read(archive, "predictions")
        graph = frame[frame.model == "graph_ssl"].reset_index(drop=True)
        behavior = frame[frame.model == "behavior"].reset_index(drop=True)
        results = {name: read(archive, name) for name in TABLES}
        results["seed_check"] = verify(archive, frame, graph)
        results["effects"], results["matched_duration"] = contrasts(graph, behavior)
        results["sign_flip"] = sign_flip(graph, behavior)
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    for name, table in results.items():
        table.to_csv(output / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
