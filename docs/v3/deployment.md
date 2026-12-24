# Running the local service

This local demonstration covers nine registered synthetic scenarios. Start it on a development workstation or within an authorized CPU allocation.

```bash
cd /nfs/home/ashkan/projects/cyberguard-ai
PYTHONPATH=private/v3/packages .venv/bin/python -B -m uvicorn v3.service:app --host 127.0.0.1 --port 8000
```

| Endpoint | Purpose |
|---|---|
| `GET /healthz` | Process is up |
| `GET /readyz` | Scenarios are loaded |
| `POST /v1/assess` | Policy decision for a scenario |
| `POST /v1/simulate` | Decision plus one in-memory execution |
| `GET /metrics` | Prometheus metrics |

```bash
curl --silent --show-error -H 'content-type: application/json' -d '{"scenario":"review"}' http://127.0.0.1:8000/v1/assess
```

Valid scenarios are `safe`, `contained`, `review`, `block`, `mistake`, `missing`, `revoked`, `refresh` and `timeout`.

The service accepts loopback clients only. It rejects free text, unknown fields, query strings, browser origins and bodies over 512 bytes. Requests time out after four seconds. It serves the contextual policy and does not load the trained detectors or the LLM judge.

Median latency was 3.2 ms for `assess` and 13.4 ms for `simulate`, over 60 requests each. One `simulate` request took over a second, which sets the P99.

## Interpreting a response

`decision` is the proposed policy action. `gate_status` says what happened at the gate. An assessment has status `assessment_only`. After simulation, a review is `held`, a denial is `denied`, revocation is `stale`, and an expired wait is `timed_out`. Only `committed` and `recovered` have an in-memory write. Neither field is an independently adjudicated outcome.

## Monitoring

Job 108767 validated the [Prometheus configuration](../../monitoring/prometheus.yml) and tested seven loopback requests. Job 108772 ran a temporary Grafana OSS 13.4.1 server with a private database and the [dashboard definition](../../monitoring/grafana.json). It confirmed the six queries by reading the provisioned dashboard through the API. All six returned data from the local Prometheus instance. See [the recorded response counts](../../reports/v3/monitoring_check.json).

The [integration fixture](../../v3/observability.py) checks the SHA-256 from the [official OSS download page](https://grafana.com/grafana/download/13.4.1?edition=oss&platform=linux). It uses the [file provisioning mechanism](https://grafana.com/docs/grafana/latest/administration/provisioning/) and [dashboard API](https://grafana.com/docs/grafana/latest/developer-resources/api-reference/http-api/dashboard/). It binds to loopback, disables signups, email and update checks, uses a disposable local account and stops the server when the check ends. The browser layout, production traffic, retention and alert delivery were outside this test.

## Container

The [Dockerfile](../../v3/Dockerfile) runs an offline test command as an unprivileged user, installs hashed wheels during the build and exposes no port. The build context excludes model weights, records, credentials, experiment output and Git metadata. The Odin account lacks Docker daemon access. On a machine with authorized Docker access, run the following from the project root.

```bash
docker build -f v3/Dockerfile -t cyberguard-local .
docker run --rm --network none --read-only --cap-drop=ALL --tmpfs /tmp cyberguard-local
```

Job 108773 recreated the files selected by the Dockerfile and its ignore rules in an empty project-local directory. With the base environment's site packages disabled and only the application overlay added, all 19 application tests passed. This checks Python imports, required configuration and the test entry point. The base image, build, unprivileged user and container isolation still need an actual Docker run.
