# Development, service and demo

Keep GitHub private and preserve the existing read-only deploy key on Odin. The launcher never commits, pushes or uploads results. Review `git status --short --branch` and `git diff --stat`. New files can be untracked and absent from a diff. The same ZIP can be extracted on your development PC into a new directory. Compare only the new source, tests, documentation and configuration with the Windows clone. Never copy a virtual environment, raw runs, models, keys or the private directory to GitHub. Review changes in the normal authenticated development environment before any publication.

## Two-minute demonstration

Open `examples/verified_cpu/dashboard.html` from the extracted archive and compare risk-only to disagreement. Show the difference between binary detection and exact triage. Then run the fixed demo on a workstation.

```bash
python -B -c "from cyberguard.demo import demonstrate; print([demonstrate(k,True) for k in ('safe','contained','review','block','mistake','missing')])"
```

The first two cases each have one in-memory receipt. A disputed audience pauses, an unregistered destination blocks, a missing required approval blocks even without malicious intent, and missing evidence pauses. Each case starts with a fresh ledger. No external actions occur.

## Optional FastAPI service

On a permitted personal workstation with API dependencies installed, start `python -m uvicorn cyberguard.api:app --host 127.0.0.1 --port 8000`. Do not publish the port, run a daemon on Odin or attach real tools. The demo exposes a fixed contextual policy with no mutable model path or caller-supplied grants. It does not expose a production inference server.

| Route | Meaning |
|---|---|
| GET /healthz | Liveness |
| GET /readyz | Registered demo readiness |
| POST /v1/assess | Classify a registered case without a receipt |
| POST /v1/simulate | Run a fresh in-memory demo |
| GET /metrics | Low-cardinality counters without user content |

A JSON body for either POST is `{"scenario":"review"}`. For simulation expect `{"scenario":"review","decision":"review","reason":"needs_confirmation","step":6,"policy":"context-v1","simulated":true,"writes":0}`. Unknown fields and IDs are rejected. The request boundary requires a declared JSON body of up to 512 bytes and uses a three-second response deadline. Configure transport limits at any enclosing server. No service is authenticated for public use.

## Offline container test

Only on a machine where containers are permitted, prepare the listed Python base image. Pin its resolved digest for release. No Docker service is needed on Odin.

```bash
docker build --network=none -t cyberguard-rtx:2 .
docker run --rm --network none --read-only --cap-drop=ALL --security-opt=no-new-privileges --pids-limit=64 --cpus=2 --memory=1g --tmpfs /tmp:rw,noexec,nosuid,size=64m --tmpfs /app/runs:rw,noexec,nosuid,size=128m,uid=10001,gid=10001 cyberguard-rtx:2 smoke
```

The example uses a temporary filesystem and discards outputs on exit. The local Python command retains them. The default CI workflow uses CPU fixtures. Optional API and graph checks are manually dispatched. CI needs its own GitHub Actions authorization and external dependency access for tooling. No workflow has been triggered here.

## Monitoring

Use monitoring/prometheus.yml only on a trusted local workstation where the demo and scraper share a loopback interface. Import monitoring/grafana.json into a local Grafana instance using a Prometheus source. A change in the exceptional-case mix is only a proxy for drift.

- **Silent monitor** — check service readiness and last scrape. Pause automatic evaluation if monitoring has failed. Keep the last known-good version and redacted receipts.
- **False alarms rise** — check safe-episode counts on independent labels. Inspect missingness, domain, role, rule and version slices. Never tune on the locked final cohort.
- **Review backlog** — check the required hold count against capacity. Preserve mandatory holds and stop new work if capacity is inadequate. A queue is never authorization.
- **Invalid comparison** — quarantine partial outputs, inspect the run manifest, classify the cause, then use an explicit retry. Preserve old versions and cumulative cost.
