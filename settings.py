from os import environ
from pathlib import Path

ROOT = Path(environ.get("HBN_ROOT", r"D:\EEG_Dataset\HBN_100Hz"))
HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
RELEASES = ("R4", "R5", "R7")
SEEDS = (2026, 2027, 2028)
SAMPLES = 250
CHANNELS = 128
BATCH = 64
EPOCHS = 12
PRETRAIN = 3
MODELS = (
    "behavior",
    "eegnet",
    "shallow",
    "tcn",
    "conformer",
    "selective",
    "graph_scratch",
    "graph_static",
    "graph_ssl",
)
