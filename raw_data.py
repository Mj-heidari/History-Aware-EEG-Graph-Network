"""Fixed electrode order, trial-local filtering and run-local normalization."""

from pathlib import Path
import json, os, hashlib, re
import numpy as np
import pandas as pd
import mne
from scipy.signal import butter, sosfiltfilt
from events import digest, discover, trial_table
from history import make_targets
from settings import SAMPLES, CHANNELS, RELEASES


def label(name):
    return re.sub(r"^EEG\s*", "", str(name).upper().strip())


def window(signal, scale):
    """Scale with previous windows, then update the state for the next trial."""
    signal = signal - np.median(signal, axis=0, keepdims=True)
    signal = sosfiltfilt(
        butter(4, [1.0, 40.0], fs=100, btype="bandpass", output="sos"), signal, axis=1
    )
    rms = np.sqrt((signal**2).mean(1))
    value = np.clip(signal / scale[:, None], -8, 8)
    return value, 0.85 * scale + 0.15 * np.clip(rms, 2, 70)


def extract(rec):
    trial, info = trial_table(
        pd.read_csv(rec["events"], sep="\t"), min_rt=0.15, max_rt=2.4
    )
    bad = set()
    if rec["channels"].exists():
        table = pd.read_csv(rec["channels"], sep="\t")
        if "status" in table:
            bad = set(map(label, table.loc[table.status.str.lower().eq("bad"), "name"]))
    rows = []
    X = []
    with mne.io.read_raw_bdf(rec["eeg"], preload=False, verbose="ERROR") as raw:
        if abs(raw.info["sfreq"] - 100) > 1e-5:
            raise ValueError("Expected 100 Hz")
        lookup = {label(n): i for i, n in enumerate(raw.ch_names)}
        names = [f"E{j+1}" for j in range(CHANNELS)]
        ids = [j for j, n in enumerate(names) if n in lookup and n not in bad]
        if len(ids) < 96:
            raise ValueError("Fewer than 96 usable electrodes")
        info["electrodes"] = len(ids)
        scale = np.full(len(ids), 15.0)
        for t in trial.itertuples():
            stop = int(np.floor(t.onset * 100 + 1e-8))
            if stop > raw.n_times or stop - SAMPLES < int(
                np.ceil((t.onset - t.foreperiod) * 100 - 1e-7)
            ):
                continue
            u = (
                raw.get_data(
                    picks=[lookup[names[j]] for j in ids],
                    start=stop - SAMPLES,
                    stop=stop,
                )
                * 1e6
            )
            if not np.isfinite(u).all() or (np.ptp(u, axis=1) > 1e-5).sum() < 90:
                continue
            value, scale = window(u, scale)
            a = np.zeros((CHANNELS, SAMPLES), dtype=np.float16)
            a[ids] = value
            X.append(a)
            rows.append((t.onset, t.rt, t.correct, t.foreperiod))
    return (
        np.asarray(rows).reshape(-1, 4),
        np.asarray(X, dtype=np.float16).reshape(-1, CHANNELS, SAMPLES),
        info,
    )


def prepare(root, out):
    records = discover(root, RELEASES)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    a = []
    tables = []
    parts = []
    seen = set()
    pipeline = [
        digest(Path(__file__)),
        digest(Path(__file__).with_name("events.py")),
        SAMPLES,
        CHANNELS,
        mne.__version__,
    ]
    for i, r in enumerate(records, 1):
        audit = {k: r[k] for k in ("subject", "release", "run", "availability")}
        a.append(audit)
        if r["availability"] not in ("available", "unknown"):
            audit["status"] = "quality"
            continue
        try:
            for field in ("eeg", "events", "channels", "sidecar"):
                path = r[field]
                audit[field + "_hash"] = digest(path) if path.exists() else ""
            if not audit["eeg_hash"] or not audit["events_hash"]:
                raise FileNotFoundError("Missing signal or events")
            if audit["eeg_hash"] in seen:
                audit["status"] = "duplicate"
                continue
            key = hashlib.sha256(
                json.dumps([pipeline, audit], sort_keys=True).encode()
            ).hexdigest()
            file = cache / (key + ".npz")
            if not file.exists():
                rows, x, stats = extract(r)
                with file.with_suffix(".tmp").open("wb") as stream:
                    np.savez(stream, x=x, rows=rows, stats=json.dumps(stats))
                os.replace(file.with_suffix(".tmp"), file)
            with np.load(file, allow_pickle=False) as z:
                rows = z["rows"]
                stats = json.loads(z["stats"].item())
            audit.update(
                stats, status="ok" if len(rows) else "empty", retained=len(rows)
            )
            if len(rows):
                seen.add(audit["eeg_hash"])
                t = pd.DataFrame(rows, columns=["onset", "rt", "correct", "foreperiod"])
                for k in ["release", "subject", "run"]:
                    t[k] = r[k]
                tables.append(t)
                parts.append(file)
        except (OSError, ValueError, RuntimeError, IndexError, KeyError, EOFError) as e:
            audit.update(status="error", reason=str(e))
        if i % 50 == 0:
            print(f"Preprocessing {i}/{len(records)}", flush=True)
    audit = pd.DataFrame(a)
    audit.to_csv(out / "recordings.csv", index=False)
    if not tables or (audit.status == "error").mean() > 0.1:
        raise ValueError(
            "Inspect recordings.csv for missing files, channel labels or sampling errors"
        )
    f = pd.concat(tables, ignore_index=True)
    if (
        f.groupby(["release", "subject", "run"]).onset.shift(-1) <= f.onset + f.rt
    ).any():
        raise ValueError("Overlapping trials")
    b, slow = make_targets(f)
    b["foreperiod"] = f.foreperiod
    keep = b.trial.gt(0)
    counts = f.subject[keep].value_counts()
    keep = (keep & f.subject.isin(counts[counts >= 10].index)).to_numpy()
    f["slow"] = slow
    f = f.loc[keep].reset_index(drop=True)
    b = b.loc[keep].reset_index(drop=True)
    if set(f.release) != set(RELEASES) or not np.isfinite(b).all().all():
        raise ValueError("Missing release or invalid features")
    path = cache / "windows.npy"
    x = np.lib.format.open_memmap(
        path, mode="w+", dtype="float16", shape=(len(f), CHANNELS, SAMPLES)
    )
    i = j = 0
    for part in parts:
        with np.load(part, allow_pickle=False) as z:
            u = z["x"]
        v = u[keep[i : i + len(u)]]
        x[j : j + len(v)] = v
        i += len(u)
        j += len(v)
    assert i == len(keep) and j == len(f)
    x.flush()
    return f, b, x
