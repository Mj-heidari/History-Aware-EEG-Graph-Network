"""Run the four-release HBN contrast-change RT experiment locally."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hbn_io import inspect, prepare
from rt_pipeline import evaluate, sequences

DEFAULT_DATA = Path(r"D:\EEG_Dataset\HBN_100Hz")


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fit(cache: Path, output: Path, *, epochs: int, device: str):
    trials = cache / "trials.csv"
    features = cache / "features.npy"
    if not trials.is_file() or not features.is_file():
        raise FileNotFoundError(f"Prepared trial table and features needed in {cache}")
    frame = pd.read_csv(trials, dtype={"subject": str, "release": str, "run": str})
    x = np.load(features, allow_pickle=False)
    frame, sequence, valid, behavior = sequences(frame, x)
    evaluate(frame, sequence, valid, behavior, output, epochs=epochs, device=device)
    versions = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "torch", "mne"):
        versions[name] = importlib.metadata.version(name)
    (output / "input_hashes.json").write_text(json.dumps({
        "trials_csv_sha256": file_hash(trials),
        "features_npy_sha256": file_hash(features),
        "feature_schema_sha256": file_hash(cache / "feature_schema.json"),
        "versions": versions, "device": device, "epochs": epochs,
    }, indent=2))
    print(f"Locked R9 results written to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["inspect", "prepare", "fit", "all"])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA,
                        help="Parent folder of R4_L100_bdf, R5_L100_bdf, R7_L100_bdf, R9_L100_bdf")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--limit", type=int, help="Prepare a small smoke-test subset; never use its results as final")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.stage in ("inspect", "all"):
        inspect(args.data, args.output / "audit")
    if args.stage in ("prepare", "all"):
        prepare(args.data, args.output / "prepared", limit=args.limit)
    if args.stage in ("fit", "all"):
        if args.limit is not None:
            parser.error("A limited preparation cannot be used for the locked R9 fit")
        fit(args.output / "prepared", args.output / "locked_R9", epochs=args.epochs, device=args.device)


if __name__ == "__main__":
    main()
