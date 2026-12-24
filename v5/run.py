"""Run one stage in a fresh process on a workstation or allocated compute node."""

from pathlib import Path
from importlib import import_module
import argparse, fcntl, os, socket, time
from .common import dump, load, sha, require

STAGES = ("data", "pilot", "trees", "neural", "freeze", "decide", "evaluate", "repeat", "verify")
GPU = {"pilot", "neural", "repeat"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--root", type=Path, default=Path("runs/reproduction"))
    args = parser.parse_args()
    require(socket.gethostname().split(".")[0] != "odin", "use a scheduled allocation")
    os.umask(0o077)
    for k, v in dict(
        OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2", CUBLAS_WORKSPACE_CONFIG=":4096:8"
    ).items():
        os.environ[k] = v
    root = args.root.resolve()
    require(root != Path("runs/v5").resolve(), "reserved for original evidence")
    os.environ["CG_RUN"] = str(root)
    root.mkdir(exist_ok=True, parents=True)
    state = root / "ledger.json"
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code = {f.name: sha(f) for f in Path(__file__).parent.iterdir() if f.suffix in (".py", ".txt", ".md")}
        ledger = load(state) if state.exists() else dict(code=code, done={}, hashes={})
        require(ledger["code"] == code, "code changed, use a fresh output directory")
        for file, digest in ledger["hashes"].items():
            require(sha(root / file) == digest, "altered evidence " + file)
        stage = args.stage
        if stage in ledger["done"]:
            print("Already verified", stage)
            return
        require(set(ledger["done"]) == set(STAGES[: STAGES.index(stage)]), "run the preceding stages first")
        if os.getenv("SLURM_JOB_ID"):
            require(os.getenv("SLURM_JOB_PARTITION") == "RTX", "wrong partition")
            if stage in GPU:
                require(
                    os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() not in ("", "-1")
                    and "," not in os.environ["CUDA_VISIBLE_DEVICES"],
                    "one GPU required",
                )
        d = root / (stage + "-" + str(time.time_ns()))
        d.mkdir()
        mod = "nets" if stage in ("pilot", "neural") else stage
        result = import_module("v5." + mod).run(d)
        require(result["validated"], "failed stage")
        dump(d / "receipt.json", result)
        ledger["done"][stage] = d.name
        ledger["hashes"].update({str(f.relative_to(root)): sha(f) for f in d.rglob("*") if f.is_file()})
        temp = root / "state.partial"
        dump(temp, ledger)
        temp.replace(state)
        print(d, result)


if __name__ == "__main__":
    main()
