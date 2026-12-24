"""Private Odin V4 launcher. No mutation of previous ledgers."""

import os, sys, time, fcntl, zipfile, subprocess, re
from pathlib import Path
from importlib import import_module
from cyberguard.common import dump, load, sha, digest, require, now, codehash, csvout, write
from cyberguard.local import check_allocation
from cyberguard.scheduler import host, TRACK, STATE
from v3.queue import account, cmd, ledger as previous, batch as template
from v3.state import utilization

ROOT = Path("runs/v4")
STATE4 = ROOT / "ledger.json"
PUB = Path("reports/v4")
PLAN = {
    "lock": (8, False, "cohort"),
    "pilot": (8, True, "cohort gate policy models actors tests"),
    "fit": (12, True, "cohort models"),
    "actors": (15, True, "cohort actors"),
    "decide": (18, False, "cohort gate policy experiment analysis"),
    "evaluate": (15, False, "cohort gate policy experiment analysis"),
    "repeat": (18, False, "cohort gate policy experiment analysis replication tests"),
    "report": (10, False, "report"),
}
BASE = [
    "v4/plan.json",
    "docs/v4/protocol.md",
    "v4/pipeline.py",
    "v4/__init__.py",
    "v3/requirements.lock",
    "v3/runtime.lock",
    "v3/plan.json",
    "reports/reproducibility_manifest.json",
    "configs/study.json",
    "checksums.json",
]


def plan():
    return load("v4/plan.json")


def state():
    return load(STATE4) if STATE4.exists() else dict(jobs=[], active=None, done={})


def path(step):
    return ROOT / state()["done"][step]


def result(step):
    return load(path(step) / "receipt.json")["result"]


def fingerprint(step):
    src = BASE + ["v4/" + m + ".py" for m in PLAN[step][2].split()]
    src += [
        "v3/" + m + ".py"
        for m in ("queue", "state", "v2compat", "analysis", "world", "cohort", "local_validation")
    ]
    if step in ("actors", "pilot"):
        src += ["private/models/" + m + "/approval.json" for m in ("actor", "judge")]
    if step == "report":
        src += ["private/v3/aux/packages.json"]
    return {f: sha(f) for f in src} | {"legacy": codehash()}


def validate(j, deep=False):
    d = ROOT / j["run"]
    r = load(d / "receipt.json")
    require(
        r["id"] == j["id"]
        and r["stage"] == j["stage"]
        and r["validated"] is True
        and r["result"]["validated"] is True,
        "worker status",
    )
    require(sha(d / "request.json") == r["request"] == j["request"], "request changed")
    if j.get("receipt"):
        require(sha(d / "receipt.json") == j["receipt"], "receipt changed")
    require(len(r["outputs"]) > 3, "empty job")
    for f, h in r["outputs"].items():
        p = d / f
        require(
            p.is_file() and p.stat().st_size > 0 and (not deep and p.stat().st_size > 5000000 or sha(p) == h),
            "output changed " + str(p),
        )
    return r


def jobscript(stage):
    # Reuse the exact environment and hardware directives already validated in V3.
    t, gpu, _ = PLAN[stage]
    raw = template("neural" if gpu else "fit")
    raw = re.sub(r"#SBATCH --time=.*", f"#SBATCH --time=00:{t:02d}:00", raw)
    raw = re.sub(r"#SBATCH --job-name=.*", "#SBATCH --job-name=cg4-" + stage, raw)
    raw = re.sub(r"#SBATCH --output=.*", "#SBATCH --output=logs/cg4-" + stage + "-%j.out", raw)
    raw = raw.replace("v3.queue worker", "v4.pipeline worker").replace(
        'TMPDIR="$PWD/private/v3"', 'TMPDIR="$PWD/private/v4"'
    )
    return raw


def worker(d):
    host(True)
    j = load(d / "request.json")
    step = j["stage"]
    check_allocation(os.environ, PLAN[step][1])
    require(d == ROOT / j["run"] and not (d / "receipt.json").exists(), "attempt")
    require(os.getenv("SLURM_NNODES", "1") == "1" and os.getenv("SLURM_NTASKS", "1") == "1", "resource scope")
    require(sha(d / "job.sbatch") == j["script"] and sha(d / "source.zip") == j["zip"], "scripts")
    require(fingerprint(step) == j["config"] and not plan()["external_scoring"], "changed config")
    for p, h in j["inputs"].items():
        require(sha(p) == h, "input changed " + p)
    s = state()
    for old in s["jobs"]:
        if old.get("validation") == "PASSED":
            validate(old, True)
    modules = dict(
        lock="cohort",
        pilot="tests",
        fit="models",
        actors="actors",
        decide="experiment",
        evaluate="analysis",
        repeat="replication",
        report="report",
    )
    start = time.monotonic()
    info = import_module("v4." + modules[step]).run(d)
    require(info["validated"] is True and fingerprint(step) == j["config"], "failed stage")
    hashes = {p.relative_to(d).as_posix(): sha(p) for p in d.rglob("*") if p.is_file()}
    dump(
        d / "receipt.json",
        dict(
            id=os.environ["SLURM_JOB_ID"],
            stage=step,
            validated=True,
            request=sha(d / "request.json"),
            result=info,
            outputs=hashes,
            finished=now(),
            wall_s=time.monotonic() - start,
        ),
    )


def reconcile(s):
    if s["active"] is None:
        return
    j = s["jobs"][s["active"]]
    require(j.get("id"), "ambiguous submission, reconcile with sacct")
    while True:
        jobs = cmd("squeue", "--me", "-h", "-o", "%A|%T").splitlines()
        status = next((x.split("|")[1] for x in jobs if x.startswith(j["id"] + "|")), None)
        if status:
            if j["status"] != status:
                j["status"] = status
                info = subprocess.run(
                    ["scontrol", "show", "job", "-o", j["id"]], text=True, capture_output=True, timeout=20
                )
                j["observed"] = re.findall(
                    r"(?:JobState|Partition|TimeLimit|TresPerNode|NumCPUs|NumNodes)=[^ ]+", info.stdout
                )
                dump(STATE4, s)
                print(j["id"], status, flush=True)
            time.sleep(8)
            continue
        a = account(j["id"])
        if a.get("End") in ("Unknown", "", None):
            time.sleep(6)
            continue
        s["active"] = None
        j.update(account=a, status=a["State"], validation="FAILED")
        try:
            require(
                a["State"] == "COMPLETED" and a["ExitCode"] == "0:0" and a["Partition"] == "RTX",
                "SLURM failure " + j["id"],
            )
            require(
                int(a["TimelimitRaw"]) == j["minutes"]
                and ("gres/gpu:2080_ti=1" in a["ReqTRES"]) == bool(j["gpu_minutes"]),
                "allocation",
            )
            r = validate(j)
            j.update(validation="PASSED", receipt=sha(ROOT / j["run"] / "receipt.json"))
            s["done"][j["stage"]] = j["run"]
            print(j["id"], "verified", j["stage"], round(r["wall_s"], 2), "s", flush=True)
        finally:
            dump(STATE4, s)
        return


def history():
    prior = load("reports/run_state.json")
    require(
        prior["totals"]["gpu_minutes"] == plan()["prior_gpu_minutes"]
        and prior["validated"] == previous()["done"],
        "prior changed",
    )
    return prior


def record(s):
    import datetime

    totals = history()["totals"].copy()
    js = []
    for j in s["jobs"]:
        a = j.get("account", {})
        if not a:
            continue
        wait = (
            (
                datetime.datetime.fromisoformat(a["Start"]) - datetime.datetime.fromisoformat(a["Submit"])
            ).total_seconds()
            if a.get("Start") not in (None, "Unknown")
            else None
        )
        name = j["stage"]
        js.append(
            dict(
                id=j["id"],
                stage=name,
                submit=a["Submit"],
                partition=a["Partition"],
                request=a["ReqTRES"],
                minutes=j["minutes"],
                gpu_minutes=j["gpu_minutes"],
                dependency=j["dependency"],
                status=a["State"],
                exit=a["ExitCode"],
                elapsed_s=int(a["ElapsedRaw"]),
                cpu_allocated_s=int(a["CPUTimeRAW"]),
                gpu_allocated_s=int(a["ElapsedRaw"]) if j["gpu_minutes"] else 0,
                queue_s=wait,
                config_sha256=digest(j["config"]),
                input_sha256=digest(j["inputs"]),
                receipt_sha256=j.get("receipt"),
                validation=j["validation"],
                log=f"logs/cg4-{name}-{j['id']}.out",
                artifacts=str(ROOT / j["run"]),
            )
        )
    utilization(js, {})
    for k in (
        "elapsed_s",
        "cpu_allocated_s",
        "gpu_allocated_s",
        "queue_s",
        "cpu_consumed_s",
        "minutes",
        "gpu_minutes",
    ):
        totals[k] = round(totals[k] + sum((r[k] or 0) for r in js), 5)
    totals["cpu_requested_minutes"] += 2 * sum(j["minutes"] for j in js)
    totals["cpu_measured_jobs"] += sum(j["cpu_consumed_s"] is not None for j in js)
    for j in s["jobs"]:
        if "account" not in j:
            totals["gpu_minutes"] += j["gpu_minutes"]
    csvout(PUB / "resource_accounting.csv", js)
    csvout(PUB / "all_jobs.csv", history()["jobs"] + js)
    dump(
        PUB / "state.json",
        dict(
            verified=s["done"],
            active=s["active"],
            totals_including_v3=totals,
            remaining_gpu_minutes=480 - totals["gpu_minutes"],
            jobs=js,
        ),
    )
    return totals


def guard(s):
    require(load(STATE)["active"] is None and previous()["active"] is None, "legacy job running")
    require(not cmd("squeue", "--me", "-h", "-o", "%A"), "outstanding job")
    require("gpu:2080_ti:" in cmd("sinfo", "-h", "-p", "RTX", "-o", "%G"), "RTX unavailable")
    ids = {j["id"] for j in history()["jobs"] + s["jobs"]}
    records = cmd("sacct", "-nXP", "-S", "2026-12-23", "--format=JobID,WorkDir,ReqTRES,TimelimitRaw")
    rows = [l.split("|") for l in records.splitlines() if l.split("|")[1] == str(Path.cwd())]
    require({r[0] for r in rows} == ids, "reconcile project jobs")
    minutes = sum(int(r[3]) for r in rows if "gres/gpu=" in r[2])
    require(
        minutes == plan()["prior_gpu_minutes"] + sum(j["gpu_minutes"] for j in s["jobs"]), "GPU sum differs"
    )
    for j in s["jobs"]:
        if j.get("validation") == "PASSED":
            validate(j)
            require(j["config"] == fingerprint(j["stage"]), "accepted source changed " + j["stage"])
    return minutes


def launch(s, step, reason=None):
    if step in s["done"]:
        validate(next(j for j in s["jobs"] if j["run"] == s["done"][step]))
        print("Already validated", step, flush=True)
        return
    used = guard(s)
    attempts = sum(j["stage"] == step for j in s["jobs"])
    require(
        attempts == 0 or attempts <= 3 and reason and len(reason) > 16, "inspect failure and document retry"
    )
    t, gpu, _ = PLAN[step]
    require(used + t * gpu <= 480 and t <= 120, "budget")
    i = list(PLAN).index(step)
    dep = "108773" if not i else load(path(list(PLAN)[i - 1]) / "receipt.json")["id"]
    name = step + "-" + str(time.time_ns())
    d = ROOT / name
    d.mkdir(mode=0o700)
    write(d / "job.sbatch", jobscript(step))
    cmd("bash", "-n", str(d / "job.sbatch"))
    config = fingerprint(step)
    inputs = load("checksums.json") | {
        str(path(k) / "receipt.json"): sha(path(k) / "receipt.json") for k in s["done"]
    }
    with zipfile.ZipFile(d / "source.zip", "x", compression=zipfile.ZIP_DEFLATED) as z:
        for f in config:
            if f.startswith(("v4/", "docs/v4/")):
                z.write(f)
    j = dict(
        stage=step,
        run=name,
        created=now(),
        dependency=dep,
        minutes=t,
        gpu_minutes=t * gpu,
        inputs=inputs,
        config=config,
        script=sha(d / "job.sbatch"),
        zip=sha(d / "source.zip"),
        retry=reason,
    )
    dump(d / "request.json", j)
    j.update(request=sha(d / "request.json"), status="SUBMITTING")
    s["active"] = len(s["jobs"])
    s["jobs"].append(j)
    dump(STATE4, s)
    jid = cmd(
        "sbatch",
        "--parsable",
        "--partition=RTX",
        *(["--gres=gpu:2080_ti:1"] if gpu else []),
        str(d / "job.sbatch"),
        str(d),
    ).split(";")[0]
    require(jid.isdigit(), "reconcile submission")
    j.update(id=jid, status="SUBMITTED")
    dump(STATE4, s)
    print("Submitted", step, jid, flush=True)
    reconcile(s)


def main(last="report", reason=None):
    host()
    with (TRACK / "submit.lock").open("a") as l:
        fcntl.flock(l, fcntl.LOCK_EX | fcntl.LOCK_NB)
        s = state()
        try:
            reconcile(s)
            if last == "status":
                return
            for step in list(PLAN)[: list(PLAN).index(last) + 1]:
                launch(s, step, reason if step == last else None)
                if step != last:
                    record(s)
        finally:
            print("Total", record(s))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:2] == ["worker"]:
        worker(Path(sys.argv[2]))
    else:
        main(*sys.argv[1:])
