"""Optional archive-only experiment. The archive lacks raw EEG, foreperiod and context-only trials."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
import tempfile, sys, zipfile
from pathlib import Path
import pandas as pd
import torch
import run
from history import make_targets
from metrics import score, summary


def main(file):
    torch.set_num_threads(2)
    with zipfile.ZipFile(file) as z:
        f = pd.read_csv(z.open("development/predictions.csv")).iloc[:, :6].copy()
    if set(f.release) != set(run.RELEASES):
        raise ValueError("Unexpected releases")
    b, f["slow"] = make_targets(f)
    b["history_missing"] = b.previous.isna().astype(float)
    b = b.fillna(0.0)
    run.MODELS = ("behavior",)
    with tempfile.TemporaryDirectory() as temp:
        parts = [
            run.fold(f, b.to_numpy(), None, r, Path(temp))[0] for r in run.RELEASES
        ]
    frame = pd.concat(parts, ignore_index=True)
    table = pd.concat([score(frame), summary(frame)], ignore_index=True)
    print(table.to_string(index=False))
    table.to_csv(Path(__file__).with_name("archive_neural.csv"), index=False)


if __name__ == "__main__":
    main(
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parent.parent / "development.zip"
    )
