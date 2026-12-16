"""Index BIDS CCD recordings and extract stimulus-anchored EEG summaries."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from rt_pipeline import REGIONS, spectral_features

RELEASES = ("R4", "R5", "R7", "R9")
FREQUENCIES = (20.0, 25.0)
RECORDING = re.compile(
    r"^(?P<subject>sub-[^_]+)_task-contrastChangeDetection"
    r"(?:_run-(?P<run>\d+))?_eeg\.bdf$", re.IGNORECASE
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def discover(root: Path) -> list[dict]:
    root = root.expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    records = []
    for release in RELEASES:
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
            run = match["run"] or "1"
            status = "unknown"
            field = f"contrastChangeDetection_{int(run)}"
            if availability is not None and field in availability and match["subject"] in availability.index:
                status = str(availability.loc[match["subject"], field]).lower()
            records.append({"release": release, "subject": match["subject"],
                            "run": run, "availability": status, "eeg": eeg,
                            "events": events, "channels": channels, "sidecar": sidecar})
    if not records:
        raise FileNotFoundError("No task-contrastChangeDetection *_eeg.bdf files were found")
    keys = [(r["release"], r["subject"], r["run"]) for r in records]
    if len(keys) != len(set(keys)):
        raise ValueError("Two BDF files share the same release, subject, and run")
    releases_by_subject = {}
    for r in records:
        releases_by_subject.setdefault(r["subject"], set()).add(r["release"])
    repeated = {s: sorted(v) for s, v in releases_by_subject.items() if len(v) > 1}
    if repeated:
        raise ValueError(f"Participant occurs in multiple releases: {list(repeated.items())[:10]}")
    train_subjects = {r["subject"] for r in records if r["release"] != "R9"}
    test_subjects = {r["subject"] for r in records if r["release"] == "R9"}
    overlap = train_subjects & test_subjects
    if overlap:
        raise ValueError(f"Development/R9 participant overlap: {sorted(overlap)[:10]}")
    return records


def trial_table(events: pd.DataFrame, *, min_rt: float, max_rt: float) -> tuple[pd.DataFrame, dict]:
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
        rs = responses.loc[(responses.onset >= stimulus.onset) &
                           (responses.onset < min(end, stimulus.onset + max_rt))]
        if rs.empty:
            continue
        response = rs.iloc[0]
        rt = float(response.onset - stimulus.onset)
        if not min_rt <= rt < max_rt:
            continue
        correct = (stimulus.value == "left_target" and response.value == "left_buttonPress") or (
            stimulus.value == "right_target" and response.value == "right_buttonPress")
        rows.append((float(stimulus.onset), rt, int(correct), stimulus.value, response.value))
    table = pd.DataFrame(rows, columns=["onset", "rt", "correct", "target", "response"])
    if not table.empty and table.onset.duplicated().any():
        raise ValueError("Duplicate stimulus anchors in events.tsv")
    audit = {"trial_starts": len(starts), "targets": len(targets),
             "responses": len(responses), "matched": len(table),
             "ambiguous_target_intervals": ambiguous}
    return table, audit


def inspect(root: Path, output: Path) -> list[dict]:
    records = discover(root)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in records:
        row = {k: str(v) for k, v in r.items()}
        row.update({name + "_exists": r[name].is_file() for name in ("events", "channels", "sidecar")})
        if r["events"].is_file():
            try:
                frame = pd.read_csv(r["events"], sep="\t", usecols=["onset", "value"])
                trial, audit = trial_table(frame, min_rt=.15, max_rt=2.4)
                row.update(audit)
                row["event_columns"] = ",".join(pd.read_csv(r["events"], sep="\t", nrows=0).columns)
            except (ValueError, KeyError) as exc:
                row["error"] = str(exc)
        rows.append(row)
    report = pd.DataFrame(rows)
    report.to_csv(output / "recording_audit.csv", index=False)
    print(report.groupby("release", sort=True).agg(recordings=("eeg", "size"),
          participants=("subject", "nunique")).to_string())
    print(f"Audit written to {output / 'recording_audit.csv'}")
    return records


def prepare(root: Path, output: Path, *, seconds: float = 2.,
            min_rt: float = .15, max_rt: float = 2.4, limit: int | None = None):
    import mne
    if seconds <= 0 or not 0 < min_rt < max_rt:
        raise ValueError("Invalid window or reaction time limits")
    records = discover(root)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        records = records[:limit]
    output.mkdir(parents=True, exist_ok=True)
    shards = output / "shards"
    shards.mkdir(exist_ok=True)
    all_features, all_trials, provenance = [], [], []
    names = sorted({name for group in REGIONS.values() for name in group},
                   key=lambda x: int(x[1:]) if x.startswith("E") else 129)
    for index, record in enumerate(records, 1):
        if record["availability"] not in ("available", "unknown"):
            print(f"[{index}/{len(records)}] skipping {record['availability']}: {record['eeg']}")
            continue
        if not record["events"].is_file():
            print(f"[{index}/{len(records)}] missing events: {record['eeg']}")
            continue
        event_digest = digest(record["events"])
        stats = record["eeg"].stat()
        cache_key = hashlib.sha256(json.dumps({
            "bdf": str(record["eeg"].resolve()), "bytes": stats.st_size,
            "mtime_ns": stats.st_mtime_ns, "events": event_digest,
            "window": seconds, "min_rt": min_rt, "max_rt": max_rt,
            "channels": names, "flicker": FREQUENCIES,
        }, sort_keys=True).encode()).hexdigest()
        shard = shards / f"{record['release']}_{record['subject']}_run-{record['run']}.npz"
        if shard.is_file():
            with np.load(shard, allow_pickle=False) as saved:
                if str(saved["cache_key"].item()) == cache_key:
                    cached = json.loads(str(saved["rows"].item()))
                    all_trials.extend(cached)
                    all_features.extend(saved["features"])
                    provenance.append(json.loads(str(saved["provenance"].item())))
                    print(f"[{index}/{len(records)}] resumed {record['subject']} run {record['run']}: {len(cached)} trials", flush=True)
                    continue
        events = pd.read_csv(record["events"], sep="\t")
        trials, audit = trial_table(events, min_rt=min_rt, max_rt=max_rt)
        if trials.empty:
            print(f"[{index}/{len(records)}] no eligible trials: {record['eeg']}")
            continue
        raw = mne.io.read_raw_bdf(record["eeg"], preload=False, verbose="ERROR")
        sfreq = float(raw.info["sfreq"])
        if abs(sfreq - 100.) > .05:
            raise ValueError(f"Expected 100 Hz BDF: {record['eeg']} has {sfreq} Hz")
        by_name = {channel.casefold(): i for i, channel in enumerate(raw.ch_names)}
        missing = [channel for channel in names if channel.casefold() not in by_name]
        if missing:
            raise ValueError(f"Missing mapped EEG channels in {record['eeg']}: {missing}")
        picks = [by_name[channel.casefold()] for channel in names]
        n_samples = int(round(seconds * sfreq))
        retained = 0
        record_trials, record_features = [], []
        for trial in trials.itertuples(index=False):
            stop = int(round(trial.onset * sfreq))
            start = stop - n_samples
            if start < 0 or stop > raw.n_times:
                continue
            eeg = raw.get_data(picks=picks, start=start, stop=stop)
            if eeg.shape != (len(names), n_samples) or not np.isfinite(eeg).all():
                continue
            feat = spectral_features(eeg, sfreq, names, FREQUENCIES)
            record_features.append(feat)
            record_trials.append({"release": record["release"],
                               "subject": record["subject"], "run": record["run"],
                               "onset": trial.onset, "rt": trial.rt,
                               "correct": trial.correct,
                               "source_bdf": str(record["eeg"])})
            retained += 1
        source_record = {"release": record["release"], "subject": record["subject"],
                           "availability": record["availability"],
                           "run": record["run"], "retained": retained,
                           "events_sha256": event_digest,
                           "sidecar_sha256": digest(record["sidecar"]) if record["sidecar"].is_file() else None,
                           "channels_sha256": digest(record["channels"]) if record["channels"].is_file() else None,
                           "sampling_hz": sfreq, "candidate_trials": audit["matched"],
                           "bdf_path": str(record["eeg"]), "bdf_bytes": stats.st_size}
        all_trials.extend(record_trials)
        all_features.extend(record_features)
        provenance.append(source_record)
        temporary = shard.with_name(shard.name + ".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, cache_key=cache_key, rows=json.dumps(record_trials),
                                features=np.asarray(record_features, dtype=np.float32),
                                provenance=json.dumps(source_record))
        os.replace(temporary, shard)
        print(f"[{index}/{len(records)}] {record['release']} {record['subject']} run {record['run']}: {retained} trials", flush=True)
    if not all_trials:
        raise ValueError("No valid CCD trial windows found; inspect recording_audit.csv")
    frame = pd.DataFrame(all_trials)
    if frame.duplicated(["release", "subject", "run", "onset"]).any():
        raise ValueError("Duplicate retained event keys")
    frame.to_csv(output / "trials.csv", index=False)
    np.save(output / "features.npy", np.stack(all_features))
    pd.DataFrame(provenance).to_csv(output / "source_audit.csv", index=False)
    (output / "feature_schema.json").write_text(json.dumps({
        "window_seconds": seconds, "min_rt": min_rt, "max_rt": max_rt,
        "flicker_hz": FREQUENCIES, "regions": REGIONS,
        "channel_order": names, "stimulus_anchor": "contrast change target onset",
        "upstream_derivative": "HBN L100 BDF; verify preprocessing provenance before online claims",
    }, indent=2))
    print(f"Saved {len(frame)} trial features to {output}")
