"""Synthetic event and recording checks for BIDS ingestion."""

from pathlib import Path

import numpy as np
import pandas as pd

from hbn_io import discover, trial_table


def test_trial_alignment_and_final_trial():
    events = pd.DataFrame(
        {
            "onset": [1.0, 1.5, 1.9, 6.0, 6.6, 6.9],
            "value": [
                "contrastTrial_start",
                "left_target",
                "left_buttonPress",
                "contrastTrial_start",
                "right_target",
                "left_buttonPress",
            ],
        }
    )
    trials, audit = trial_table(events, min_rt=0.15, max_rt=2.4)
    assert len(trials) == 2
    np.testing.assert_allclose(trials.rt, [0.4, 0.3])
    assert trials.correct.tolist() == [1, 0]
    assert audit["trial_starts"] == 2


def test_discover_four_release_folders(tmp_path: Path):
    for release in ("R4", "R5", "R7", "R9"):
        folder = tmp_path / f"{release}_L100_bdf" / f"sub-{release}" / "eeg"
        folder.mkdir(parents=True)
        (folder / f"sub-{release}_task-contrastChangeDetection_run-1_eeg.bdf").touch()
    recordings = discover(tmp_path)
    assert len(recordings) == 4
    assert recordings[0]["events"].name.endswith("_events.tsv")
