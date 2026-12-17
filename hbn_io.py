"""Index BIDS CCD recordings and extract stimulus-anchored EEG summaries."""

from __future__ import annotations

import hashlib
import mne
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from rt_pipeline import REGIONS, spectral_features, sequences

RELEASES = ("R4", "R5", "R7", "R9")
FREQUENCIES = (20.0, 25.0)
RECORDING = re.compile(
    r"^(?P<subject>sub-[^_]+)_task-contrastChangeDetection"
    r"(?:_run-(?P<run>\d+))?_eeg\.bdf$",
    re.IGNORECASE,
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def discover(root: Path, releases=RELEASES) -> list[dict]:
    root = root.expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    records = []
    for release in releases:
        folder = root / f"{release}_L100_bdf"
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing release folder: {folder}")
        participants_file = folder / "participants.tsv"
        availability = None
        if participants_file.is_file():
            participants = pd.read_csv(participants_file, sep="\t", dtype=str)
            if "participant_id" not in participants:
                raise ValueError(f"participant_id absent from {participants_file}")
            if participants.participant_id.duplicated().any():
                raise ValueError(f"Duplicate participant_id in {participants_file}")
            participants["participant_id"] = participants.participant_id.str.lower()
            availability = participants.set_index("participant_id")
        for eeg in sorted(folder.rglob("*.bdf")):
            match = RECORDING.match(eeg.name)
            if not match:
                continue
            events = eeg.with_name(eeg.name[:-8] + "_events.tsv")
            channels = eeg.with_name(eeg.name[:-8] + "_channels.tsv")
            sidecar = eeg.with_name(eeg.name[:-8] + "_eeg.json")
            if not sidecar.is_file():
                sidecar = folder / "task-contrastChangeDetection_eeg.json"
            run = str(int(match["run"] or "1"))
            status = "unknown"
            field = f"contrastChangeDetection_{int(run)}"
            if (
                availability is not None
                and field in availability
                and match["subject"].lower() in availability.index
            ):
                status = (
                    str(availability.loc[match["subject"].lower(), field])
                    .strip()
                    .lower()
                )
            records.append(
                {
                    "release": release,
                    "subject": match["subject"].lower(),
                    "run": run,
                    "availability": status,
                    "eeg": eeg,
                    "events": events,
                    "channels": channels,
                    "sidecar": sidecar,
                }
            )
    if not records:
        raise FileNotFoundError(
            "No task-contrastChangeDetection *_eeg.bdf files were found"
        )
    keys = [(r["release"], r["subject"], r["run"]) for r in records]
    if len(keys) != len(set(keys)):
        raise ValueError("Two BDF files share the same release, subject, and run")
    releases_by_subject = {}
    for r in records:
        releases_by_subject.setdefault(r["subject"], set()).add(r["release"])
    repeated = {s: sorted(v) for s, v in releases_by_subject.items() if len(v) > 1}
    if repeated:
        raise ValueError(
            f"Participant occurs in multiple releases: {list(repeated.items())[:10]}"
        )
    return records


def trial_table(
    events: pd.DataFrame, *, min_rt: float, max_rt: float
) -> tuple[pd.DataFrame, dict]:
    if not {"onset", "value"} <= set(events):
        raise ValueError("events.tsv needs onset and value columns")
    events = events[["onset", "value"]].copy()
    events["onset"] = pd.to_numeric(events.onset, errors="coerce")
    events = events.loc[events.onset.notna()].sort_values("onset", kind="mergesort")
    events["value"] = events.value.astype(str).str.strip()
    starts = events.loc[events.value.eq("contrastTrial_start"), "onset"].to_numpy(float)
    targets = events.loc[events.value.isin(("left_target", "right_target"))]
    responses = events.loc[events.value.isin(("left_buttonPress", "right_buttonPress"))]
    if len(starts) == 0 or targets.empty:
        raise ValueError("No contrast trial starts or target events in events.tsv")
    starts = np.sort(starts)
    rows = []
    ambiguous = 0
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else np.inf
        ts = targets.loc[(targets.onset >= start) & (targets.onset < end)]
        if len(ts) != 1:
            ambiguous += 1
            continue
        stimulus = ts.iloc[0]
        rs = responses.loc[
            (responses.onset >= stimulus.onset)
            & (responses.onset < min(end, stimulus.onset + max_rt))
        ]
        if rs.empty:
            continue
        response = rs.iloc[0]
        rt = float(response.onset - stimulus.onset)
        if not min_rt <= rt < max_rt:
            continue
        correct = (
            stimulus.value == "left_target" and response.value == "left_buttonPress"
        ) or (
            stimulus.value == "right_target" and response.value == "right_buttonPress"
        )
        rows.append(
            (float(stimulus.onset), rt, int(correct), stimulus.value, response.value)
        )
    table = pd.DataFrame(rows, columns=["onset", "rt", "correct", "target", "response"])
    if not table.empty and table.onset.duplicated().any():
        raise ValueError("Duplicate stimulus anchors in events.tsv")
    audit = {
        "trial_starts": len(starts),
        "targets": len(targets),
        "responses": len(responses),
        "matched": len(table),
        "ambiguous_target_intervals": ambiguous,
    }
    return table, audit


def extract(r):
    trials, audit = trial_table(
        pd.read_csv(r["events"], sep="\t"), min_rt=0.15, max_rt=2.4
    )
    if trials.empty:
        return [], [], audit
    names = [n for region in REGIONS.values() for n in region]
    if r["channels"].exists():
        table = pd.read_csv(r["channels"], sep="\t")
        if "status" in table:
            bad = set(table.loc[table.status.str.lower() == "bad", "name"])
            names = [n for n in names if n not in bad]
    rows, features = [], []
    with mne.io.read_raw_bdf(r["eeg"], preload=False, verbose="ERROR") as raw:
        if abs(raw.info["sfreq"] - 100) > 1e-5:
            raise ValueError("Expected 100 Hz")
        lookup = {
            re.sub(r"^EEG\s*", "", name.strip().upper()): i
            for i, name in enumerate(raw.ch_names)
        }
        picks = [lookup[n] for n in names]
        for t in trials.itertuples():
            stop = int(np.floor(t.onset * 100 + 1e-8))
            if stop < 200 or stop > raw.n_times:
                continue
            signal = raw.get_data(picks=picks, start=stop - 200, stop=stop)
            if not np.isfinite(signal).all() or not np.ptp(signal, axis=1).any():
                continue
            features.append(spectral_features(signal, 100, names, FREQUENCIES))
            rows.append([t.onset, t.rt, t.correct])
    return rows, features, dict(audit, sensors=",".join(names))


def dataset(root, out, releases, blocked=(), hashes=()):
    records = discover(root, releases)
    cache = out.parent / "cache"
    cache.mkdir(exist_ok=True)
    audit, frames, arrays = [], [], []
    seen = set(hashes)
    for i, r in enumerate(records, 1):
        a = {k: str(v) for k, v in r.items()}
        audit.append(a)
        if r["subject"] in blocked or r["availability"] not in ("available", "unknown"):
            a["status"] = "overlap" if r["subject"] in blocked else "quality"
            continue
        try:
            for field in ("eeg", "events", "channels", "sidecar"):
                path = r[field]
                a[field + "_hash"] = digest(path) if path.exists() else ""
            if a["eeg_hash"] in seen:
                a["status"] = "duplicate recording"
                continue
            key = hashlib.sha256(
                json.dumps(
                    [
                        a,
                        digest(Path(__file__)),
                        digest(Path(__file__).with_name("rt_pipeline.py")),
                        mne.__version__,
                    ],
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            file = cache / (key + ".npz")
            if file.exists():
                with np.load(file, allow_pickle=False) as z:
                    rows, x, stats = (
                        z["rows"],
                        z["features"],
                        json.loads(z["stats"].item()),
                    )
            else:
                rows, x, stats = extract(r)
                tmp = file.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez(f, rows=rows, features=x, stats=json.dumps(stats))
                os.replace(tmp, file)
            a.update(stats, retained=len(rows), status="ok" if len(rows) else "empty")
            if len(rows):
                seen.add(a["eeg_hash"])
                frame = pd.DataFrame(rows, columns=["onset", "rt", "correct"])
                for k in ("subject", "release", "run"):
                    frame[k] = r[k]
                frames.append(frame)
                arrays.append(x)
        except (
            ValueError,
            KeyError,
            OSError,
            RuntimeError,
            IndexError,
            EOFError,
        ) as err:
            a.update(status="error", reason=str(err))
            print(r["eeg"], err)
        if i % 50 == 0 or i == len(records):
            print(f"{i}/{len(records)} recordings", flush=True)
    report = pd.DataFrame(audit)
    report.to_csv(out / "recordings.csv", index=False)
    if not frames:
        raise ValueError("No valid runs. Check recordings.csv")
    meta = pd.concat(frames, ignore_index=True)
    meta.groupby("release").agg(
        subjects=("subject", "nunique"), trials=("rt", "size")
    ).to_csv(out / "counts.csv")
    if set(meta.release) != set(releases) or (report.status == "error").mean() > 0.1:
        raise ValueError(
            "Missing release or >10% recording errors. Inspect recordings.csv."
        )
    return sequences(meta, np.concatenate(arrays)), report
