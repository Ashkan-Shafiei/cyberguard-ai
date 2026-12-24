"""Reproduce the dataset audit in a temporary directory on a local workstation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import os, socket
from .dataset import run
from .verify import audit

if __name__ == "__main__":
    if socket.gethostname().split(".")[0] == "odin":
        raise SystemExit("Use the scheduled verification stage on this host")
    os.umask(0o077)
    with TemporaryDirectory(dir=".") as tmp:
        folder = Path(tmp)
        run(folder)
        audit(folder, folder)
        if (folder / "quality.csv").read_text() != Path("reports/v6/quality.csv").read_text():
            raise SystemExit("Results differ. Check the Python and NumPy versions.")
        print("Matched the saved dataset audit.")
