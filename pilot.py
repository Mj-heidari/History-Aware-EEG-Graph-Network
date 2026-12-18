"""Optional V4 archive benchmark. No raw EEG or R9 access."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
import zipfile, sys
from pathlib import Path
import pandas as pd
import numpy as np
from history import history
from baseline import tree

HERE = Path(__file__).resolve().parent


def evaluate(file):
    with zipfile.ZipFile(file) as z:
        s = pd.read_csv(z.open("split.csv"))
        p = pd.read_csv(z.open("predictions.csv"))
    if set(s.release) != {"R4", "R5", "R7"}:
        raise ValueError("Expected development releases only")
    x = history(s).to_numpy()
    y = np.log(s.rt.to_numpy())
    rows = []
    for name in ["V4_validation", "R4", "R5", "R7"]:
        test = (
            s.split == "validation" if name == "V4_validation" else s.release == name
        ).to_numpy()
        if set(s.subject[test]) & set(s.subject[~test]):
            raise ValueError("Overlapping subjects")
        ids = s.subject[test].to_numpy()
        preds = {}
        if name == "V4_validation":
            for field in ["subject", "release", "run", "onset", "rt"]:
                np.testing.assert_array_equal(
                    s[field][test].to_numpy(), p[field].to_numpy()
                )
            for key in ["behavior", "ms_graph"]:
                preds["V4_" + key] = p[key + "_log_rt"].values
        for loss in ["squared_error", "absolute_error"]:
            preds[loss] = tree(loss).fit(x[~test], y[~test]).predict(x[test])
        for scale in ["log", "ms"]:
            f = (lambda a: a) if scale == "log" else (lambda a: 1000 * np.exp(a))
            scores = (
                pd.DataFrame({k: abs(f(v) - f(y[test])) for k, v in preds.items()})
                .groupby(ids)
                .mean()
            )
            for model in scores:
                delta = (scores.absolute_error - scores[model]).values
                ci = np.quantile(
                    np.random.default_rng(2026)
                    .choice(delta, (5000, len(delta)))
                    .mean(1),
                    [0.025, 0.975],
                )
                rows.append(
                    [
                        name,
                        len(scores),
                        test.sum(),
                        scale,
                        model,
                        scores[model].mean(),
                        delta.mean(),
                        *ci,
                        (delta < 0).sum(),
                    ]
                )
    table = pd.DataFrame(
        rows,
        columns=[
            "test",
            "people",
            "trials",
            "scale",
            "model",
            "macro_mae",
            "absolute_minus_model",
            "low",
            "high",
            "improved",
        ],
    )
    print(table.round(6).to_string(index=False))
    table.to_csv(HERE / "pilot_metrics.csv", index=False)


if __name__ == "__main__":
    evaluate(
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else HERE.parent / "selective_rank_2028.zip"
    )
