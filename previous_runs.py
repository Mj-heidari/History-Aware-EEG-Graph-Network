"""Exploratory post-hoc scoring from two separate experiments. No training or model selection."""

from pathlib import Path
import pandas as pd, zipfile, sys
from diagnostics import decompose, contrasts


def compare(v4, v5):
    with zipfile.ZipFile(v4) as z:
        a = pd.read_csv(z.open("locked_R9/predictions.csv"))
    with zipfile.ZipFile(v5) as z:
        b = pd.read_csv(z.open("development/predictions.csv"))
    assert set(a.release) == {"R9"} and set(b.release) == {"R4", "R5", "R7"}
    first = decompose(
        a,
        pd.DataFrame(
            {
                k: a[k + "_log_rt"]
                for k in [
                    "graph_change",
                    "ms_graph",
                    "graph_current",
                    "behavior",
                    "ridge",
                ]
            }
        ),
    )
    second = decompose(
        b,
        b[
            [
                "behavior_memory",
                "paired_graph",
                "current_graph",
                "median_tree",
                "squared_tree",
            ]
        ],
    )
    x = contrasts(
        first,
        [
            ("graph_change", "behavior"),
            ("ms_graph", "behavior"),
            ("ms_graph", "graph_current"),
            ("ms_graph", "ridge"),
        ],
    )
    y = contrasts(
        second,
        [
            ("paired_graph", "behavior_memory"),
            ("current_graph", "behavior_memory"),
            ("median_tree", "squared_tree"),
        ],
    )
    table = pd.concat([x.assign(study="V4 R9"), y.assign(study="V5 development")])
    table.to_csv(Path(__file__).with_name("previous_runs.csv"), index=False)
    print(table.round(7).to_string(index=False))


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    compare(*(sys.argv[1:] or [root / "locked_R9.zip", root / "development.zip"]))
