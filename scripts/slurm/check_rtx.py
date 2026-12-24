"""SLURM job entry point. Use the same guards and output receipts as the other workers."""
from pathlib import Path
import sys
import os

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from cyberguard.scheduler import worker

if __name__=="__main__":
    os.umask(0o077)
    worker("probe",*sys.argv[1:])
