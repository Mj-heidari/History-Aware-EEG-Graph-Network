"""Behavior-only reconstruction from V5 scored rows. Kept separate from raw EEG results."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "3")
import zipfile, sys
from pathlib import Path
import pandas as pd
import numpy as np
from history import make_targets
from baseline import crossfit, apply_pair, cutoff
from metrics import score, summary


def run(file):
    with zipfile.ZipFile(file) as z:
        f = pd.read_csv(z.open("development/predictions.csv"))
    assert (
        set(f.release) == {"R4", "R5", "R7"}
        and f.groupby("subject").release.nunique().max() == 1
    )
    x, slow = make_targets(f)
    x = x.to_numpy()
    y = np.log(f.rt.to_numpy())
    rows = []
    for r in sorted(f.release.unique()):
        test = f.release.eq(r).values
        train = ~test
        oof, models = crossfit(
            x[train], y[train], slow[train], f.subject.to_numpy()[train]
        )
        pred = apply_pair(models, x[test])
        rows.append(
            f[test].assign(
                model="archive_tree",
                predicted_log_rt=pred[:, 0],
                score=pred[:, 1],
                slow=slow[test],
                cutoff=cutoff(slow[train], oof[:, 1]),
            )
        )
    result = pd.concat(rows, ignore_index=True)
    out = pd.concat([score(result), summary(result)], ignore_index=True)
    out.to_csv(Path(__file__).with_name("archive_pilot.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    run(
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parent.parent / "development.zip"
    )
