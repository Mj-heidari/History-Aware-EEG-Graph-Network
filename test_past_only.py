"""Small regression checks for sequence boundaries and label chronology."""

import numpy as np
import pandas as pd
from rt_pipeline import sequences


def test_history_never_uses_future_rt():
    frame = pd.DataFrame(
        {
            "release": ["R4"] * 4,
            "subject": ["a"] * 4,
            "run": ["one"] * 4,
            "onset": [3.0, 6.0, 9.0, 12.0],
            "rt": [0.4, 0.5, 0.3, 0.7],
            "correct": [1, 1, 0, 1],
        }
    )
    features = np.arange(72, dtype=np.float32).reshape(4, 6, 3)
    _, sequence, mask, behavior = sequences(frame, features)
    assert mask.sum(axis=1).tolist() == [1, 2, 3, 4]
    np.testing.assert_array_equal(sequence[1, -2:], features[:2])
    frame.loc[3, "rt"] = 0.1
    _, _, _, changed = sequences(frame, features)
    np.testing.assert_array_equal(changed[:3], behavior[:3])


def test_run_boundary_resets_history():
    frame = pd.DataFrame(
        {
            "release": ["R4"] * 2,
            "subject": ["a"] * 2,
            "run": ["one", "two"],
            "onset": [3.0, 6.0],
            "rt": [0.4, 0.5],
            "correct": [1, 1],
        }
    )
    _, _, mask, behavior = sequences(frame, np.ones((2, 6, 3), dtype=np.float32))
    assert mask.sum(axis=1).tolist() == [1, 1]
    assert (behavior[:, 5] == 0).all()
