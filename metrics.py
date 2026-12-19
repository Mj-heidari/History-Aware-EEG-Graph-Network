import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.special import expit


def score(frame):
    records = []
    for (model, release), g in frame.groupby(["model", "release"]):
        err = g.predicted_log_rt - np.log(g.rt)
        raw = 1000 * (np.exp(g.predicted_log_rt) - g.rt)

        def macro(v):
            return v.groupby(g.subject).mean().mean()

        slow = g.dropna(subset=["slow", "score"])
        row = dict(
            model=model,
            release=release,
            people=g.subject.nunique(),
            trials=len(g),
            mae=macro(abs(err)),
            mae_ms=macro(abs(raw)),
            rmse=(err.pow(2).groupby(g.subject).mean() ** 0.5).mean(),
        )
        if slow.slow.nunique() == 2:
            y = slow.slow.to_numpy()
            label = (slow.score >= slow.cutoff).values
            sensitivity = label[y == 1].mean()
            specificity = 1 - label[y == 0].mean()
            row.update(
                eligible=len(y),
                positive=int(y.sum()),
                prevalence=y.mean(),
                auroc=roc_auc_score(y, slow.score),
                ap=average_precision_score(y, slow.score),
                balanced_accuracy=(sensitivity + specificity) / 2,
                sensitivity=sensitivity,
                specificity=specificity,
                brier=np.mean((expit(slow.score) - y) ** 2),
            )
        records.append(row)
    return pd.DataFrame(records)


def summary(frame):
    return score(frame.assign(release="All"))


def export(frame, out):
    individual(frame, out)
    frame.to_csv(out / "predictions.csv", index=False)
    score(frame).to_csv(out / "by_release.csv", index=False)
    table = summary(frame).sort_values("mae")
    table.to_csv(out / "metrics.csv", index=False)
    print(table.round(5).to_string(index=False), flush=True)
    rows = []
    for unit in ("log", "ms"):
        diff = (
            frame.predicted_log_rt - np.log(frame.rt)
            if unit == "log"
            else 1000 * (np.exp(frame.predicted_log_rt) - frame.rt)
        )
        a = abs(diff).groupby([frame.subject, frame.model]).mean().unstack()
        if a.isna().any().any():
            raise ValueError("Incomplete paired evaluation")
        idx = np.random.default_rng(2026).integers(len(a), size=(5000, len(a)))
        for model in a:
            if model == "graph_ssl":
                continue
            delta = (a.graph_ssl - a[model]).values
            lo, hi = np.quantile(delta[idx].mean(1), [0.025, 0.975])
            rows.append([unit, model, delta.mean(), lo, hi, (delta < 0).mean()])
    pd.DataFrame(
        rows, columns=["unit", "control", "delta", "low", "high", "fraction_improved"]
    ).to_csv(out / "paired.csv", index=False)


def individual(frame, out):
    rows = []
    for (model, release, person), g in frame.groupby(["model", "release", "subject"]):
        row = dict(
            model=model,
            release=release,
            subject=person,
            mae=abs(g.predicted_log_rt - np.log(g.rt)).mean(),
            mae_ms=1000 * abs(np.exp(g.predicted_log_rt) - g.rt).mean(),
        )
        sub = g.dropna(subset=["slow"])
        if sub.slow.nunique() == 2:
            row.update(
                auroc=roc_auc_score(sub.slow, sub.score),
                ap=average_precision_score(sub.slow, sub.score),
            )
        rows.append(row)
    data = pd.DataFrame(rows)
    data.to_csv(out / "participants.csv", index=False)
    if "auroc" not in data:
        raise ValueError("No participants with both classes")
    macro = data.groupby("model").agg(
        eligible_people=("auroc", "count"), auroc=("auroc", "mean"), ap=("ap", "mean")
    )
    macro.to_csv(out / "within_person.csv")
    rows = []
    for metric in ("auroc", "ap"):
        w = data.pivot(index="subject", columns="model", values=metric).dropna()
        idx = np.random.default_rng(2026).integers(len(w), size=(5000, len(w)))
        for control in w:
            if control == "graph_ssl":
                continue
            d = (w.graph_ssl - w[control]).to_numpy()
            ci = np.quantile(d[idx].mean(1), [0.025, 0.975])
            rows.append([metric, control, len(w), d.mean(), *ci, (d > 0).mean()])
    pd.DataFrame(
        rows,
        columns=[
            "metric",
            "control",
            "people",
            "delta",
            "low",
            "high",
            "fraction_improved",
        ],
    ).to_csv(out / "classification_pairs.csv", index=False)
