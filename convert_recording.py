"""Convert one audited CCD BIDS recording to the manifest used by rt_pipeline.

Use the EEGDash HBN trial-table parser, then inspect the emitted trial rows
against the source events.tsv. No trial is inferred from EEG response markers.
"""
import argparse
import hashlib
import json
import importlib.metadata
from pathlib import Path

import mne
import numpy as np
import pandas as pd


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("eeg", "events", "channels", "output", "release", "subject", "run"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    source, events, out = Path(args.eeg), Path(args.events), Path(args.output)
    if source.suffix.lower() == ".bdf":
        raw = mne.io.read_raw_bdf(source, preload=False, verbose="ERROR")
    elif source.suffix.lower() == ".edf":
        raw = mne.io.read_raw_edf(source, preload=False, verbose="ERROR")
    elif source.suffix.lower() == ".fif":
        raw = mne.io.read_raw_fif(source, preload=False, verbose="ERROR")
    else:
        raise ValueError("Convert the source EEG to BDF, EDF, or FIF before using this script")
    wanted = json.loads(Path(args.channels).read_text())
    missing = [c for c in wanted if c not in raw.ch_names]
    if missing:
        raise ValueError(f"Requested EEG channels absent: {missing}")
    raw.pick(wanted).reorder_channels(wanted)
    out.mkdir(parents=True, exist_ok=True)
    target = out / (source.stem + "_eeg.npy")
    np.save(target, raw.get_data().astype(np.float32))
    try:
        from eegdash.hbn import build_trial_table
    except ImportError as exc:
        raise RuntimeError("Install EEGDash and pin its exact version for HBN trial parsing") from exc
    trials = build_trial_table(pd.read_csv(events, sep="\t"))
    required = {"stimulus_onset", "rt_from_stimulus", "correct"}
    if required - set(trials):
        raise ValueError(f"Unexpected EEGDash trial columns; inspect parser and source events: {sorted(trials.columns)}")
    result = pd.DataFrame({"subject": args.subject, "release": args.release, "run": args.run,
        "onset": pd.to_numeric(trials.stimulus_onset, errors="coerce"),
        "rt": pd.to_numeric(trials.rt_from_stimulus, errors="coerce"),
        "correct": pd.to_numeric(trials.correct, errors="coerce"),
        "eeg_path": str(target.resolve()), "sfreq": raw.info["sfreq"]})
    result = result.loc[result.onset.notna() & result.rt.gt(0)].copy()
    if result.empty or result.duplicated(["subject", "run", "onset"]).any():
        raise ValueError("No valid trials or duplicated stimulus onsets")
    result.to_csv(out / (source.stem + "_trials.csv"), index=False)
    (out / (source.stem + "_provenance.json")).write_text(json.dumps({
        "source_eeg": str(source.resolve()), "source_eeg_sha256": sha256(source),
        "source_events": str(events.resolve()), "source_events_sha256": sha256(events),
        "n_retained": len(result), "sampling_hz": raw.info["sfreq"],
        "channels": wanted,
        "versions": {name: importlib.metadata.version(name) for name in ("mne", "eegdash", "numpy", "pandas")}}, indent=2))


if __name__ == "__main__":
    main()
