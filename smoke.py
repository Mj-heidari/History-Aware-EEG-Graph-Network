"""Optional synthetic integration test. Requires pyedflib. Does not read the HBN dataset."""

import tempfile, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from pyedflib import highlevel
import run, train


def smoke():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        run.ROOT = root
        run.OUT = root / "out"
        run.SEEDS = (2026,)
        train.PRETRAIN = 1
        train.EPOCHS = 2
        headers = highlevel.make_signal_headers(
            [f"E{i+1}" for i in range(128)], sample_frequency=100
        )
        rng = np.random.default_rng(2026)
        for release in run.RELEASES:
            folder = root / (release + "_L100_bdf")
            folder.mkdir()
            for person in range(4):
                name = f"sub-{release}{person}_task-contrastChangeDetection_run-1"
                events = []
                for j in range(16):
                    target = 6 * j + 3
                    rt = 0.65 + 0.11 * (j % 5) + rng.uniform(-0.03, 0.03)
                    events.extend(
                        [
                            (6 * j, "contrastTrial_start"),
                            (target, "left_target"),
                            (target + rt, "left_buttonPress"),
                        ]
                    )
                pd.DataFrame(events, columns=["onset", "value"]).to_csv(
                    folder / (name + "_events.tsv"), index=False, sep="\t"
                )
                highlevel.write_edf(
                    str(folder / (name + "_eeg.bdf")),
                    rng.normal(0, 10, (128, 9600)),
                    headers,
                    file_type=3,
                )
        run.execute()
        with zipfile.ZipFile(run.OUT / "V6_results.zip") as z:
            assert z.testzip() is None
            scores = pd.read_csv(z.open("metrics.csv"))
            assert len(scores) == 10 and scores.auroc.notna().all()
            assert (scores.trials == 180).all() and (scores.eligible == 132).all()
            assert len(pd.read_csv(z.open("paired.csv"))) == 18
            assert len(pd.read_csv(z.open("classification_pairs.csv"))) == 18
            assert all(
                "split.csv" not in n and "recordings.csv" not in n for n in z.namelist()
            )
        run.execute()
        print("Synthetic run and resume passed")


if __name__ == "__main__":
    smoke()
