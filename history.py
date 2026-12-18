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


def memory(frame, mask):
    """Past outcomes aligned to the corresponding EEG windows. Right-aligned, oldest first."""
    aux = np.zeros((len(frame), 10, 3), dtype=np.float32)
    for ids in frame.groupby(
        ["release", "subject", "run"], sort=False
    ).indices.values():
        onset = frame.onset.to_numpy()[ids]
        y = np.log(frame.rt.to_numpy()[ids])
        hit = frame.correct.to_numpy()[ids]
        for j, i in enumerate(ids):
            if j == 0:
                continue
            start = max(0, j - 10)
            count = j - start
            if count != mask[i, :-1].sum():
                raise ValueError("Mismatched memory length")
            if np.any(onset[start:j] + np.exp(y[start:j]) >= onset[j]):
                raise ValueError("Response unavailable at forecast time")
            aux[i, -count:] = np.column_stack(
                [
                    y[start:j],
                    hit[start:j] - 0.5,
                    np.log1p(onset[j] - onset[start:j]) / 4,
                ]
            )
    return aux
