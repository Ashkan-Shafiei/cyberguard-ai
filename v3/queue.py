"""One launch lock shared with V2. Jobs are identified by their immutable attempt paths."""

import fcntl, os, re, sys, time, subprocess
from pathlib import Path
from cyberguard.common import load, dump, sha, digest, require, now, codehash, write
from cyberguard.scheduler import STATE, TRACK, host
from cyberguard.local import check_allocation

RUN = Path("runs/v3")
STATE3 = RUN / "ledger.json"
# minutes, accelerator, predecessor, sources
PLAN = {
    "compat_pilot": (12, True, "integrity", "v2compat"),
    "compat_study": (35, True, "compat_pilot", "v2compat"),
    "integrity": (10, False, None, "integrity"),
    "lock": (10, False, "compat_study", "cohort"),
    "llmcheck": (12, True, "lock", "cohort score v2compat"),
    "llm": (40, True, "llmcheck", "cohort score v2compat"),
    "fit": (20, False, "llm", "cohort features learn"),
    "neural": (20, True, "fit", "cohort features neural learn"),
    "freeze": (10, True, "neural", "cohort features learn neural design world score v2compat"),
    "evaluate": (30, True, "freeze", "cohort features learn neural design world analysis score v2compat"),
    "replicate": (30, True, "evaluate", "cohort features learn neural design world analysis score v2compat"),
    "checks": (15, False, "evaluate", "*"),
    "publish_local": (12, False, "checks", "portfolio"),
    "rescore": (15, True, "publish_local", "reproduction cohort score v2compat"),
    "retrain": (5, True, "rescore", "reproduction neural learn features cohort"),
    "release": (8, False, "observability", "*"),
    "observability": (10, False, "report_update", "*"),
    "report_update": (8, False, "assurance", "portfolio local_validation report_update"),
    "assurance": (
        12,
        False,
        "retrain",
        "assurance external upstream service test_v3 test_contracts world cohort local_validation prepare_validation",
    ),
}


def cmd(*args):
    return subprocess.check_output(args, text=True, timeout=45).strip()


def ledger():
    return load(STATE3) if STATE3.is_file() else dict(jobs=[], done={}, active=None)


def account(jid):
    keys = "JobIDRaw,Partition,State,ExitCode,Submit,Start,End,ElapsedRaw,TimelimitRaw,ReqTRES,AllocTRES,CPUTimeRAW"
    out = cmd("sacct", "-nXP", "-j", str(jid), "--format=" + keys)
    for line in out.splitlines():
        if line.startswith(str(jid) + "|"):
            return dict(zip(keys.split(","), line.split("|")))
    return {}


def path(stage):
    return RUN / ledger()["done"][stage]


def receipt(stage):
    return load(path(stage) / "receipt.json")["result"]


def capacity(total, minutes, attempt):
    require(total >= 45 and total + minutes <= 480 and 0 <= attempt <= 3, "GPU ceiling or attempt limit")


def fingerprint(stage):
    files = PLAN[stage][3].split()
    src = list(Path("v3").glob("*.py")) if "*" in files else [Path("v3", f + ".py") for f in files]
    src += [Path("v3/queue.py"), Path("configs/study.json"), Path("checksums.json")]
    src += [
        p for p in (Path("v3/plan.json"), Path("v3/requirements.lock")) if p.exists() and stage != "integrity"
    ]
    if stage in ("assurance", "report_update", "observability", "release"):
        src += [
            Path("private/v3/aux/packages.json"),
            Path("monitoring/grafana.json"),
            Path("monitoring/prometheus.yml"),
        ]
        src += list(Path("reports/upstream").glob("*.json"))
    if stage in ("observability", "release"):
        src += [
            Path("v3/Dockerfile"),
            Path("v3/Dockerfile.dockerignore"),
            Path(".github/workflows/v3-local.yml"),
        ]
    if stage == "integrity":
        src += [Path("private/v3", k + ".json") for k in ("actor", "judge")]
    if stage in ("llm", "llmcheck", "rescore", "compat_pilot", "compat_study"):
        src += [Path("private/models", k, "approval.json") for k in ("actor", "judge")]
    return {str(p): sha(p) for p in src} | {"V2": codehash()}


def batch(stage):
    t, gpu, _, _ = PLAN[stage]
    gres = "#SBATCH --gres=gpu:2080_ti:1\n" if gpu else ""
    return f"""#!/usr/bin/env bash
#SBATCH --partition=RTX
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem={16 if gpu else 8}G
{gres}#SBATCH --time={t // 60:02}:{t % 60:02}:00
#SBATCH --job-name=cg3-{stage}
#SBATCH --output=logs/cg3-{stage}-%j.out
set -euo pipefail
umask 077
cd /nfs/home/ashkan/projects/cyberguard-ai
[[ "$SLURM_JOB_PARTITION" == RTX && -n "$SLURM_JOB_ID" ]] || exit 70
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$PWD/private/hf" CUDA_CACHE_PATH="$PWD/runs/.cuda-cache" TMPDIR="$PWD/private/v3"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="$PWD/private/v3/mpl" XDG_CACHE_HOME="$PWD/private/v3/cache" PYTHONHASHSEED=0 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
{"" if stage.startswith(("integrity", "compat_")) else 'export PYTHONPATH="$PWD/private/v3/packages"'}
exec .venv/bin/python -B -u -m v3.queue worker "$1"
"""


def worker(folder):
    host(True)
    j = load(folder / "request.json")
    stage = j["stage"]
    check_allocation(os.environ, PLAN[stage][1])
    require(
        os.getenv("SLURM_NNODES", "1") == "1" and os.getenv("SLURM_NTASKS", "1") == "1", "resource mismatch"
    )
    require(folder == RUN / j["run"] and not (folder / "receipt.json").exists(), "wrong folder")
    require(fingerprint(stage) == j["config"], "source changed")
    require(
        sha(folder / "job.sbatch") == j["script_hash"] and sha(folder / "source.zip") == j["source_zip"],
        "worker snapshot changed",
    )
    for k in ledger()["done"]:
        previous = path(k)
        result = load(previous / "receipt.json")
        require(
            all(sha(previous / name) == h for name, h in result["outputs"].items()),
            "dependency integrity " + k,
        )
    for p, h in j["inputs"].items():
        require(sha(p) == h, "input changed " + p)
    source = {
        "compat_pilot": "v2compat",
        "compat_study": "v2compat",
        "integrity": "integrity",
        "lock": "cohort",
        "llm": "score",
        "llmcheck": "score",
        "fit": "learn",
        "neural": "neural",
        "freeze": "design",
        "evaluate": "analysis",
        "replicate": "analysis",
        "checks": "checks",
        "publish_local": "portfolio",
        "rescore": "reproduction",
        "retrain": "reproduction",
        "assurance": "assurance",
        "report_update": "report_update",
        "observability": "observability",
        "release": "report_update",
    }[stage]
    from importlib import import_module

    result = import_module("v3." + source).run(folder, stage)
    require(fingerprint(stage) == j["config"], "source changed")
    outputs = {p.relative_to(folder).as_posix(): sha(p) for p in folder.rglob("*") if p.is_file()}
    require(bool(result) and len(outputs) > 2, "empty artifacts")
    dump(
        folder / "receipt.json",
        dict(
            id=os.environ["SLURM_JOB_ID"],
            run=j["run"],
            stage=stage,
            signature=digest(j),
            result=result,
            outputs=outputs,
            finished=now(),
        ),
    )


def verify(j):
    d = RUN / j["run"]
    r = load(d / "receipt.json")
    require(
        all(r[k] == j[k] for k in ("id", "stage", "run"))
        and r["signature"] == digest(load(d / "request.json")) == j["signature"],
        "receipt mismatch",
    )
    require(
        all(
            (d / k).is_file()
            and (d / k).stat().st_size > 0
            and ((d / k).stat().st_size > 5000000 or sha(d / k) == h)
            for k, h in r["outputs"].items()
        ),
        "invalid outputs",
    )
    require(r["result"].get("validated") is True, "worker did not certify")
    return r


def monitor(s):
    if s["active"] is None:
        return
    j = s["jobs"][s["active"]]
    require(j.get("id"), "ambiguous submission, reconcile by name and time")
    for i in range(1000):
        q = cmd("squeue", "--me", "-h", "-o", "%A|%T")
        if any(row.startswith(j["id"] + "|") for row in q.splitlines()):
            status = next(row.split("|")[1] for row in q.splitlines() if row.startswith(j["id"] + "|"))
            if j["status"] != status:
                j["status"] = status
                dump(STATE3, s)
                print(j["id"], status, flush=True)
                ctrl = subprocess.run(
                    ["scontrol", "show", "job", "-o", j["id"]], capture_output=True, text=True
                )
                if ctrl.returncode == 0:
                    j["observed"] = re.findall(
                        r"(?:JobState|Partition|TimeLimit|TresPerNode|NumCPUs|NumNodes)=[^ ]+", ctrl.stdout
                    )
                    dump(STATE3, s)
            time.sleep(12)
            continue
        a = account(j["id"])
        if a.get("End") in (None, "", "Unknown"):
            time.sleep(12)
            continue
        s["active"] = None
        j.update(account=a, status=a["State"], validation="FAILED")
        try:
            require(
                a["State"] == "COMPLETED" and a["ExitCode"] == "0:0" and a["Partition"] == "RTX",
                "scheduler failure",
            )
            require(
                int(a["TimelimitRaw"]) == j["minutes"]
                and ("gres/gpu:2080_ti=1" in a["ReqTRES"]) == bool(j["gpu_minutes"]),
                "allocation mismatch",
            )
            r = verify(j)
            s["done"][j["stage"]] = j["run"]
            j["validation"] = "PASSED"
            print(j["id"], r["result"], flush=True)
        finally:
            dump(STATE3, s)
        return
    raise RuntimeError("still active, resume")


def launch(stage, retry=None):
    s = ledger()
    monitor(s)
    if stage == "resume":
        return
    if stage in s["done"]:
        verify(next(j for j in s["jobs"] if j["run"] == s["done"][stage]))
        print("Already validated", stage)
        return
    prior = load(STATE)
    require(prior["active"] is None and prior["signature"] == codehash(), "V2 active or changed")
    require(not cmd("squeue", "--me", "-h", "-o", "%A"), "outstanding job")
    require("gpu:2080_ti:" in cmd("sinfo", "-h", "-p", "RTX", "-o", "%G"), "RTX unavailable")
    t, gpu, prev, _ = PLAN[stage]
    attempts = sum(j["stage"] == stage for j in s["jobs"])
    require(not attempts or (retry and len(retry) > 12), "inspect log, fix and document retry")
    total = prior["gpu_minutes"] + sum(j["gpu_minutes"] for j in s["jobs"])
    capacity(total, t * gpu, attempts)
    require(not prev or prev in s["done"], "missing predecessor")
    run = stage + "-" + str(time.time_ns())
    d = RUN / run
    d.mkdir(mode=0o700)
    script = d / "job.sbatch"
    write(script, batch(stage))
    cmd("bash", "-n", str(script))
    inputs = load("checksums.json")
    dep = "108738"
    if stage not in ("integrity", "compat_pilot", "compat_study"):
        inputs["docs/v3/experimental_protocol.md"] = sha("docs/v3/experimental_protocol.md")
    if stage in ("report_update", "release"):
        proxy = (
            Path(
                next(
                    r["artifacts"]
                    for r in load("reports/run_state.json")["jobs"]
                    if r["id"] == "108733" and r["validation"] == "PASSED"
                )
            )
            / "study/outcomes.csv"
        )
        inputs[str(proxy.relative_to(Path.cwd()))] = sha(proxy)
    for k in s["done"]:
        j = next(j for j in s["jobs"] if j["run"] == s["done"][k])
        r = verify(j)
        inputs[str(path(k) / "receipt.json")] = sha(path(k) / "receipt.json")
        if k == prev:
            dep = r["id"]
    request = dict(
        run=run,
        stage=stage,
        minutes=t,
        gpu_minutes=t * gpu,
        dependency=dep,
        config=fingerprint(stage),
        inputs=inputs,
        created=now(),
        retry=retry,
        script_hash=sha(script),
    )
    import zipfile

    with zipfile.ZipFile(d / "source.zip", "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name in request["config"]:
            if name.startswith("v3/"):
                z.write(name)
    request["source_zip"] = sha(d / "source.zip")
    dump(d / "request.json", request)
    j = dict(**request, status="SUBMITTING", signature=digest(request))
    s["active"] = len(s["jobs"])
    s["jobs"].append(j)
    dump(STATE3, s)
    jid = cmd(
        "sbatch",
        "--parsable",
        "--partition=RTX",
        *(["--gres=gpu:2080_ti:1"] if gpu else []),
        str(script),
        str(d),
    ).split(";")[0]
    require(jid.isdigit(), "uncertain submission")
    j.update(id=jid, status="SUBMITTED")
    dump(STATE3, s)
    print("Submitted", stage, jid, flush=True)
    monitor(s)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "worker":
        worker(Path(sys.argv[2]))
    else:
        host()
        with (TRACK / "submit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            launch(*sys.argv[1:])
