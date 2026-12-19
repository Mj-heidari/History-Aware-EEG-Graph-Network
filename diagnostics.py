"""Within-run decomposition for scoring only. Centered data never enter fitting."""

import pandas as pd
import numpy as np


def decompose(frame, predictions):
    keys = [frame.subject, frame.run]
    e = predictions.sub(np.log(frame.rt), axis=0)
    bias = e.groupby(keys).transform("mean")
    components = {
        "total_mse": e**2,
        "run_bias_mse": bias**2,
        "within_run_mse": (e - bias) ** 2,
    }
    averages = {name: v.groupby(frame.subject).mean() for name, v in components.items()}
    np.testing.assert_allclose(
        averages["total_mse"],
        averages["run_bias_mse"] + averages["within_run_mse"],
        atol=1e-12,
    )
    return averages


def interval(delta):
    delta = np.asarray(delta)
    idx = np.random.default_rng(2026).integers(len(delta), size=(5000, len(delta)))
    return [len(delta), delta.mean(), *np.quantile(delta[idx].mean(1), [0.025, 0.975])]


def contrasts(data, comparisons):
    rows = []
    for model, ref in comparisons:
        for unit, wide in data.items():
            rows.append(
                [
                    model,
                    ref,
                    unit,
                    wide[model].mean(),
                    wide[ref].mean(),
                    *interval(wide[model] - wide[ref]),
                ]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "model",
            "reference",
            "component",
            "model_mse",
            "reference_mse",
            "people",
            "difference",
            "low",
            "high",
        ],
    )


def evaluate(frame, out):
    base = frame[frame.model == "graph_ssl"].reset_index(drop=True)
    names = frame.model.unique()
    matrix = {}
    for name in names:
        a = frame[frame.model == name].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            a[["subject", "run", "onset"]], base[["subject", "run", "onset"]]
        )
        matrix[name] = a.predicted_log_rt
    data = decompose(base, pd.DataFrame(matrix))
    contrasts(data, [("graph_ssl", n) for n in names if n != "graph_ssl"]).to_csv(
        out / "error_decomposition.csv", index=False
    )
    rows = []
    for release in ["All"] + sorted(base.release.unique()):
        use = base.prev_prediction.notna()
        if release != "All":
            use = use & (base.release == release)
        g = base[use]
        obs = np.log(g.rt)
        for k, delta in {
            "log_mae": abs(g.predicted_log_rt - obs) - abs(g.prev_prediction - obs),
            "mae_ms": 1000
            * (
                abs(np.exp(g.predicted_log_rt) - g.rt)
                - abs(np.exp(g.prev_prediction) - g.rt)
            ),
        }.items():
            rows.append(
                [release, k, len(g), *interval(delta.groupby(g.subject).mean())]
            )
    pd.DataFrame(
        rows,
        columns=[
            "release",
            "unit",
            "trials",
            "people",
            "aligned_minus_previous",
            "low",
            "high",
        ],
    ).to_csv(out / "trial_alignment.csv", index=False)
