"""Join durable receipts to top-level SLURM accounts without charging steps twice."""

from pathlib import Path
import datetime, csv
from cyberguard.common import sha, load, dump, csvout, digest, now, codehash
from cyberguard.scheduler import STATE, TRACK
from .queue import RUN, ledger, account, cmd

REPORT = Path("reports")


def cpu_seconds(value):
    """SLURM TotalCPU may include days, hours and fractional seconds."""
    days, sep, clock = value.rpartition("-")
    parts = [float(v) for v in clock.split(":")]
    if len(parts) not in (2, 3):
        raise ValueError("unrecognized SLURM time")
    return round((int(days) * 86400 if sep else 0) + sum(x * 60**i for i, x in enumerate(reversed(parts))), 6)


def utilization(rows, prior):
    ids = ",".join(str(r["id"]) for r in rows if r["id"])
    if not ids:
        return
    records = {}
    for line in cmd("sacct", "-nP", "-j", ids, "--format=JobIDRaw,TotalCPU,MaxRSS,AllocCPUS").splitlines():
        task, total_cpu, rss, cpu_count = line.split("|")
        records[task] = (total_cpu, rss, cpu_count)
    for r in rows:
        i = r["id"]
        previous = prior.get(i, {})
        r["cpu_consumed_s"] = previous.get("cpu_consumed_s")
        r["batch_max_rss"] = previous.get("batch_max_rss")
        if i in records and r["status"] in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT"):
            # Top level TotalCPU already includes its batch and extern steps.
            r["cpu_consumed_s"] = cpu_seconds(records[i][0])
            r["batch_max_rss"] = records.get(i + ".batch", ("", None, ""))[1]


def status():
    base = load(STATE)
    v = ledger()
    rows = []
    dep = None
    js = [*base["jobs"][:4], dict(id="108738", stage="checksum", run=None, minutes=0), *base["jobs"][4:]]
    # A separate CPU hash request in this checkout was cancelled. No receipt or dependency.
    js.append(dict(id="108754", stage="checksum_cancelled", run=None, minutes=0, dependency=""))
    prior = {}
    if (REPORT / "resource_accounting.csv").is_file():
        prior = {r["id"]: r for r in csv.DictReader(open(REPORT / "resource_accounting.csv"))}
    for j in sorted(js + v["jobs"], key=lambda item: int(item.get("id", "999999999"))):
        old = "config" not in j
        i = j.get("id", "")
        name = j["stage"]
        root = TRACK if old else RUN
        d = root / j["run"] if j.get("run") else None
        a = j.get("account") or (account(i) if i else {})
        if not a and i in prior and prior[i]["status"] == "COMPLETED":
            rows.append(prior[i])
            dep = i
            continue

        def dt(key):
            return datetime.datetime.fromisoformat(a[key])

        wait = (
            (dt("Start") - dt("Submit")).total_seconds()
            if a.get("Start") not in (None, "", "Unknown")
            else None
        )
        gpu = j["minutes"] if old else j["gpu_minutes"]
        log = "logs/" + ("cg-" if old else "cg3-") + name + "-" + i + ".out"
        receipt = d / "receipt.json" if d else None
        valid = j.get("validation", "PENDING")
        if name == "checksum_cancelled":
            valid = "CANCELLED, no output accepted"
        if old and a.get("State") == "COMPLETED" and a.get("ExitCode") == "0:0":
            valid = (
                "scheduler only"
                if not d
                else (
                    "model gate BLOCKED"
                    if name == "pilot" and load(receipt)["result"]["model_gate"] != "READY"
                    else "PASSED"
                )
            )
        rows.append(
            dict(
                id=i,
                stage=name,
                submit=a.get("Submit", j.get("created")),
                partition=a.get("Partition", "RTX"),
                request=a.get("ReqTRES"),
                minutes=a.get("TimelimitRaw", j["minutes"]),
                gpu_minutes=gpu,
                dependency="108740" if name == "compat_pilot" else j.get("dependency", dep),
                status=a.get("State", j.get("status", "")).split(" by ")[0],
                exit=a.get("ExitCode"),
                elapsed_s=a.get("ElapsedRaw"),
                cpu_allocated_s=a.get("CPUTimeRAW"),
                queue_s=wait,
                gpu_allocated_s=a.get("ElapsedRaw") if gpu else 0,
                validation=valid,
                config_sha256=(sha("configs/study.json") if d else None) if old else digest(j["config"]),
                input_sha256=(digest(load("checksums.json")) if d else None) if old else digest(j["inputs"]),
                signature=base["signature"] if old and d else j.get("signature"),
                log=log if d else None,
                artifacts=str(d) if d else None,
                receipt_sha256=sha(receipt) if receipt and receipt.is_file() else None,
            )
        )
        dep = i
    utilization(rows, prior)
    csvout(REPORT / "resource_accounting.csv", rows)
    csvout(
        REPORT / "experiment_registry.csv",
        [
            dict(
                experiment=r["stage"],
                job=r["id"],
                artifact=r["artifacts"],
                validation=r["validation"],
                config=r["config_sha256"],
                receipt=r["receipt_sha256"],
                status=r["status"],
            )
            for r in rows
        ],
    )
    total = {
        k: sum(int(r.get(k) or 0) for r in rows)
        for k in ("minutes", "gpu_minutes", "elapsed_s", "cpu_allocated_s", "gpu_allocated_s")
    }
    total.update(
        cpu_requested_minutes=sum(
            int(r["minutes"])
            * int(next(k.split("=")[1] for k in r["request"].split(",") if k.startswith("cpu=")))
            for r in rows
            if r.get("request")
        ),
        cpu_consumed_s=round(sum(float(r.get("cpu_consumed_s") or 0) for r in rows), 6),
        cpu_measured_jobs=sum(r.get("cpu_consumed_s") not in ("", None) for r in rows),
        queue_s=sum(float(r.get("queue_s") or 0) for r in rows),
    )
    result = dict(
        as_of=now(),
        v2_signature=codehash(),
        v2_active=base["active"],
        v2_model_gate=base["model_status"],
        jobs=rows,
        totals=total,
        remaining_gpu_minutes=480 - total["gpu_minutes"],
        v3_active=v["active"],
        validated=v["done"],
        resume=".venv/bin/python -B -m v3.pipeline",
    )
    dump(REPORT / "run_state.json", result)
    return result


if __name__ == "__main__":
    print(status()["totals"])
