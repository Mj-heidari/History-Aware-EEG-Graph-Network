"""Behavioral features from events strictly before the prediction boundary."""

import numpy as np
import pandas as pd


def history(frame):
    group = ["release", "subject", "run"]
    if frame.groupby(group).onset.diff().le(0).any():
        raise ValueError("Trial onsets must increase within each run")
    y = np.log(frame.rt)
    rows = []
    for ids in frame.groupby(group, sort=False).indices.values():
        log = y.to_numpy()[ids]
        on = frame.onset.to_numpy()[ids]
        correct = frame.correct.to_numpy()[ids]
        for j, i in enumerate(ids):
            past = log[:j]
            b = {"trial": j, "elapsed": on[j] - on[0]}
            if j:
                b["previous"] = past[-1]
                b["correct"] = correct[j - 1]
                b["since_response"] = on[j] - on[j - 1] - np.exp(past[-1])
                b["previous_baseline_difference"] = past[-1] - np.median(past)
                b["fraction_correct"] = correct[:j].mean()
                for n in (3, 5, 10, 30):
                    a = past[-n:]
                    b[f"mean_{n}"] = a.mean()
                    b[f"median_{n}"] = np.median(a)
                    b[f"sd_{n}"] = a.std()
            rows.append((i, b))
    return pd.DataFrame(dict(rows)).T.sort_index().reset_index(drop=True)


def make_targets(frame):
    """Eligibility is known at onset. Only the outcome uses the current response."""
    b = history(frame)
    q = frame.groupby(["release", "subject", "run"], sort=False).rt.transform(
        lambda v: v.shift(1).rolling(20, min_periods=5).quantile(0.8)
    )
    slow = np.where(q.notna(), (frame.rt > q).astype(float), np.nan)
    b["threshold_known"] = q.notna().astype(float)
    b["threshold_log"] = np.log(q).fillna(b.median_5)
    return b, slow
