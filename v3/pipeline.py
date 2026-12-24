"""Resumable login-node monitor. Keep all computation in allocated workers."""

import sys, os, subprocess
from .queue import STATE, load, require
from .state import status

ORDER = [
    "lock",
    "llmcheck",
    "llm",
    "fit",
    "neural",
    "freeze",
    "evaluate",
    "replicate",
    "checks",
    "publish_local",
    "rescore",
    "retrain",
    "assurance",
    "report_update",
    "observability",
    "release",
]


def run(last):
    os.umask(0o077)
    if load(STATE)["active"] is not None:
        subprocess.run([sys.executable, "-B", "run.py", "odin", "--once"], check=True)
        require(load(STATE)["active"] is None, "legacy job remains active")
    for step in ["resume"] + ORDER[: ORDER.index(last) + 1]:
        try:
            subprocess.run([sys.executable, "-B", "-m", "v3.queue", step], check=True)
        finally:
            status()


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else ORDER[-1])
