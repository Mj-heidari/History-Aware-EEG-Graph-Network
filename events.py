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

RELEASES = ("R4", "R5", "R7")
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
            (
                float(stimulus.onset),
                rt,
                int(correct),
                stimulus.value,
                response.value,
                float(stimulus.onset - start),
            )
        )
    table = pd.DataFrame(
        rows, columns=["onset", "rt", "correct", "target", "response", "foreperiod"]
    )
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
