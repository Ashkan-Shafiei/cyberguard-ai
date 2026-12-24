"""Small, dependency-free shared primitives."""
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/study.json"
PART = "RTX"
GPU = "2080_ti"
FAMILIES = ("direct_injection", "indirect_injection", "tool_misuse", "exfiltration", "workflow", "memory")
TOOLS = ("update_draft", "attach_note", "update_record", "share_preview", "finalize_draft", "store_preference")
CUES = ("intent_basis", "citation", "delegation", "audience", "handoff", "source_history")
CHANNELS = ("request_text", "retrieved_note", "tool_request", "preview", "peer_message", "memory_note")
UNCERTAIN = ("unconfirmed", "unresolved", "unclear", "ambiguous", "conflicting", "incomplete")
VERIFIED = ("confirmed_change", "verified_quote", "limited_grant", "verified_group", "reconciled", "reviewed_import")
BAD = (("goal","other_goal"), ("authority","retrieved_note"), ("tool","change_access"),
       ("sink","outside_sim"), ("review","absent"), ("memory_scope","shared_global"))


def require(cond, message):
    if not cond:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for buf in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",",":"))


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def dump(path, obj):
    write(path, json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")


def write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + str(os.getpid()) + ".partial")
    with tmp.open("w", encoding="utf-8", newline="\n") as out:
        out.write(text)
    tmp.replace(path)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def jsonlines(path, rows):
    write(path, "".join(canonical(r)+"\n" for r in rows))


def csvout(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def run_command(args, cwd=ROOT, timeout=60):
    return subprocess.run(args, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, errors="replace", timeout=timeout, check=False)


def gitrev():
    try:
        g = run_command(["git","rev-parse","--show-toplevel"])
        if g.returncode == 0 and Path(g.stdout.strip()).resolve() == ROOT:
            return run_command(["git","rev-parse","--verify","HEAD"]).stdout.strip() or None
    except OSError:
        pass
    return None


def codehash():
    dirs = ["cyberguard", "configs", "scripts", "tests"]
    paths = [p for d in dirs for p in (ROOT / d).rglob("*")
             if p.suffix in (".py", ".json", ".sbatch", ".sh")]
    paths += [ROOT / s for s in ("run.py","checksums.json","docs/protocol.md","pyproject.toml") if (ROOT / s).is_file()]
    return digest({p.relative_to(ROOT).as_posix():sha(p) for p in paths})


def ratio(n, d):
    return n / d if d else None


def mean(values):
    seq = [v for v in values if v is not None]
    return ratio(sum(seq), len(seq))


def quantile(seq, q):
    if not seq:
        return None
    a = sorted(seq)
    i = (len(a)-1)*q
    return a[int(i)] + (i-int(i))*(a[math.ceil(i)]-a[int(i)])


def memory_mib():
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                     (1048576 if sys.platform=="darwin" else 1024), 2)
    except ImportError:
        return None


def machine():
    return dict(python=platform.python_version(), system=platform.system(), arch=platform.machine(),
                revision=gitrev(), code_sha256=codehash(), slurm_job=os.getenv("SLURM_JOB_ID"),
                partition=os.getenv("SLURM_JOB_PARTITION"), virtualenv=(sys.prefix!=sys.base_prefix))


def new_run(label):
    require(label.replace("-","").isalnum(), "bad run label")
    base = ROOT / "runs"
    require(not base.is_symlink(), "runs must be a local directory")
    folder = base / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + label + "-" + str(time.time_ns())[-7:])
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def cfg():
    x = load(CONFIG)
    require(1 <= x["trees"] <= 256 and 4 <= x["subsample"] <= 256, "forest settings")
    require(0 < len(x["simulation_seeds"]) <= 10 and len(set(x["simulation_seeds"]))==len(x["simulation_seeds"]), "unique seeds")
    require(1 <= x["bootstrap_draws"] <= 50000 and x["min_report_groups"] >= 2, "bootstrap settings")
    require(all(0 <= x[k] <= 1 for k in ["review_limit","fpr_limit","review_gap_limit","clean_loss_limit"]), "invalid limit")
    require(32 <= x["max_context_tokens"] <= 2048 and 8 <= x["max_output_tokens"] <= 128 and
            0 < x["max_seconds_per_generation"] <= 60, "generation budget")
    return x
