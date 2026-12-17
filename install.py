"""Install dependencies in the selected Python interpreter."""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            str(Path(__file__).with_name("requirements.txt")),
        ]
    )
    import torch

    print(
        sys.executable,
        torch.__version__,
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    )
