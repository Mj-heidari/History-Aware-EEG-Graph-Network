from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, welch

BANDS = ((4.0, 8.0), (8.0, 13.0), (13.0, 30.0))
# Fixed EGI GSN 200 sensor groups, checked against the net channel map.
# The six summaries are scalp sensor aggregates, not source localization.
REGIONS = {
    "frontal": ("E22", "E15", "E14", "E25", "E11", "E124"),
    "central": ("E37", "E31", "E106", "E105"),
    "parietal": ("E53", "E61", "E62", "E79", "E87"),
    "occipital": ("E72", "E75", "E76", "E83"),
    "temporal_left": ("E46", "E51", "E59"),
    "temporal_right": ("E109", "E98", "E92"),
}


def spectral_features(
    signal: np.ndarray,
    sfreq: float,
    names: list[str],
    flicker_hz: tuple[float, float] | None = None,
) -> np.ndarray:
    """Return six regional vectors of log band power plus two stimulus frequencies.

    Append five late-minus-early changes using the HBN frequency ranges.
    """
    if signal.ndim != 2 or signal.shape[0] != len(names):
        raise ValueError("EEG must be channels by samples with matching channel names")
    if sfreq < 64 or signal.shape[1] < sfreq:
        raise ValueError("Sampling rate/window too small for 4--30 Hz band power")
    sos = butter(
        4, [1.0, min(40.0, sfreq * 0.45)], btype="bandpass", fs=sfreq, output="sos"
    )
    signal = sosfiltfilt(sos, signal, axis=-1)
    freqs, psd = welch(
        signal, fs=sfreq, nperseg=min(signal.shape[1], int(2 * sfreq)), axis=-1
    )
    lookup = {name.casefold(): i for i, name in enumerate(names)}
    out = []
    for members in REGIONS.values():
        idx = [lookup[n.casefold()] for n in members if n.casefold() in lookup]
        if not idx:
            raise ValueError(f"No retained channel in region {members}")
        powers = []
        for lo, hi in BANDS:
            mask = (freqs >= lo) & (freqs < hi)
            powers.append(np.log10(np.maximum(np.mean(psd[idx][:, mask]), 1e-20)))
        if flicker_hz is not None:
            for f in flicker_hz:
                if f <= 0 or f >= sfreq / 2:
                    raise ValueError("Invalid flicker frequency")
                mask = np.abs(freqs - f) <= 1.0
                powers.append(np.log10(np.maximum(np.mean(psd[idx][:, mask]), 1e-20)))
        out.append(powers)
    # Compare successive seconds inside the same pre-target window.
    # These are descriptive temporal changes, not post-target samples.
    if signal.shape[1] != 200 or sfreq != 100:
        raise ValueError("V5 expects 200 samples at 100 Hz")
    f, p = welch(signal.reshape(len(names), 2, 100), fs=sfreq, nperseg=100, axis=-1)
    ranges = [(4, 8), (8, 13), (13, 30), (19, 22), (24, 27)]
    for row, members in zip(out, REGIONS.values()):
        idx = [lookup[n.casefold()] for n in members if n.casefold() in lookup]
        for lo, hi in ranges:
            power = p[idx][:, :, (f >= lo) & (f < hi)].mean(axis=(0, 2))
            row.append(float(np.diff(np.log10(power.clip(min=1e-20)))[0]))
    return np.asarray(out, dtype=np.float32)


def sequences(meta: pd.DataFrame, features: np.ndarray, history: int = 10):
    """Build lagged behavior and masked EEG histories within each subject/run."""
    if len(meta) != len(features) or features.ndim != 3:
        raise ValueError("Trial metadata and EEG features do not align")
    if meta.duplicated(["release", "subject", "run", "onset"]).any():
        raise ValueError("Duplicate events: audit source event matching")
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite EEG features")
    order = np.lexsort(
        (
            meta.onset.to_numpy(),
            meta.run.astype(str).to_numpy(),
            meta.subject.astype(str).to_numpy(),
            meta.release.astype(str).to_numpy(),
        )
    )
    m = meta.iloc[order].reset_index(drop=True)
    x = features[order]
    if (
        not np.isfinite(m[["rt", "correct", "onset"]].to_numpy(float)).all()
        or (m.rt <= 0).any()
    ):
        raise ValueError("Invalid trial data")
    if (
        m.groupby(["release", "subject", "run"]).onset.shift(-1) <= m.onset + m.rt
    ).any():
        raise ValueError("Previous response unavailable before next target")
    n, regions, channels = x.shape
    if history < 0:
        raise ValueError("history must be nonnegative")
    seq = np.zeros((n, history + 1, regions, channels), dtype=np.float32)
    mask = np.zeros((n, history + 1), dtype=bool)
    beh = np.zeros((n, 8), dtype=np.float32)
    groups = m.groupby(["release", "subject", "run"], sort=False).indices
    for ids in groups.values():
        ids = np.asarray(ids)
        for j, i in enumerate(ids):
            earlier = ids[max(0, j - history) : j]
            current = np.r_[earlier, i]
            seq[i, -len(current) :] = x[current]
            mask[i, -len(current) :] = True
            previous = ids[max(0, j - 5) : j]
            valid = previous[
                np.isfinite(m.rt.to_numpy()[previous]) & (m.rt.to_numpy()[previous] > 0)
            ]
            logs = np.log(m.rt.to_numpy()[valid]) if len(valid) else np.array([])
            beh[i] = [
                np.median(logs) if len(logs) else 0.0,
                np.mean(logs) if len(logs) else 0.0,
                np.std(logs) if len(logs) else 0.0,
                logs[-1] if len(logs) else 0.0,
                (
                    float(m.correct.iloc[valid[-1]])
                    if len(valid) and np.isfinite(m.correct.iloc[valid[-1]])
                    else 0.0
                ),
                min(len(valid), 5) / 5.0,
                np.log1p(j),
                np.log1p(float(m.onset.iloc[i]) - float(m.onset.iloc[ids[0]])),
            ]
    return m, seq, mask, beh
