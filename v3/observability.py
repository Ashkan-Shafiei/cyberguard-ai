"""One private, ephemeral Grafana and Prometheus integration on the RTX CPU partition."""

import base64
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import yaml
from cyberguard.common import sha, load, dump, require
from .local_validation import process, monitor, port, DEBS
from .queue import path

PACKAGE = "grafana_13.4.1_50820429376_linux_amd64.deb"
URL = "https://dl.grafana.com/grafana/release/13.4.1/" + PACKAGE
CHECKSUM = "df7525dc6bb7b971cc2fda58c25b9ad1823daf71954e8c2f2a57f1b2c1529850"


def extract(pkg, root, include):
    """Only copy regular project-local runtime files. No install hooks or package links."""
    with subprocess.Popen(["dpkg-deb", "--fsys-tarfile", pkg], stdout=subprocess.PIPE) as p:
        with tarfile.open(fileobj=p.stdout, mode="r|") as tf:
            for t in tf:
                name = Path(t.name)
                require(not name.is_absolute() and ".." not in name.parts, "invalid member")
                if not t.isfile() or not include(name.as_posix()):
                    continue
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(t) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 512)
                if t.mode & 0o111:
                    target.chmod(0o700)
        require(p.wait() == 0, "package read")


def unpack(root):
    require(sha(DEBS / PACKAGE) == CHECKSUM, "Grafana archive changed")
    extract(
        DEBS / PACKAGE,
        root,
        lambda name: (
            name in ("usr/sbin/grafana", "usr/bin/grafana", "usr/share/grafana/bin/grafana")
            or (
                name.startswith("usr/share/grafana/public/build/") and name.endswith((".js", ".json", ".css"))
            )
            or name.startswith(
                (
                    "usr/share/grafana/conf/",
                    "usr/share/grafana/data/plugins-bundled/",
                    "usr/share/grafana/plugins-bundled/",
                    "usr/share/grafana/public/plugins/",
                    "var/lib/grafana/plugins-bundled/",
                    "usr/share/grafana/public/emails/",
                    "usr/share/grafana/public/img/",
                    "usr/share/grafana/public/app/plugins/",
                    "usr/share/grafana/public/views/",
                    "usr/share/grafana/public/locales/",
                )
            )
        ),
    )
    pkg = DEBS / "prometheus.deb"
    require(sha(pkg) == load(DEBS / "packages.json")["prometheus"]["sha256"], "Prometheus archive changed")
    extract(pkg, root, lambda name: name in ("usr/bin/prometheus", "usr/bin/promtool"))


def dashboard(root, temp, prom, expressions):
    home = root / "usr/share/grafana"
    bundled = [p for p in root.rglob("plugin.json") if load(p).get("id") == "prometheus"]
    require(len(bundled) == 1, "packaged Prometheus data source required")
    print("Bundled Prometheus data source", bundled[0].relative_to(root), flush=True)
    binary = next(
        p for p in (home / "bin/grafana", root / "usr/sbin/grafana", root / "usr/bin/grafana") if p.is_file()
    )
    server = "http://127.0.0.1:" + str(port())
    dashboard = load("monitoring/grafana.json")
    provision = temp / "provisioning"
    for resource in ("datasources", "dashboards", "plugins", "alerting", "access-control"):
        (provision / resource).mkdir(parents=True)
    (temp / "dashboards").mkdir()
    shutil.copyfile("monitoring/grafana.json", temp / "dashboards/dashboard.json")
    uid = "local-prom"
    source = dict(
        name="Prometheus",
        type="prometheus",
        uid=uid,
        access="proxy",
        url=prom,
        isDefault=True,
        editable=False,
        jsonData=dict(timeInterval="1s"),
    )
    provider = dict(
        name="local", type="file", disableDeletion=True, options=dict(path=str(temp / "dashboards"))
    )
    (provision / "datasources/local.yml").write_text(yaml.safe_dump(dict(apiVersion=1, datasources=[source])))
    (provision / "dashboards/local.yml").write_text(yaml.safe_dump(dict(apiVersion=1, providers=[provider])))
    (temp / "plugins").mkdir()
    env = dict(
        PATH="/usr/bin:/bin",
        HOME=str(temp),
        TMPDIR=str(temp),
        LANG="C.UTF-8",
        GOMAXPROCS="2",
        NO_PROXY="localhost,127.0.0.1",
        HTTP_PROXY="http://127.0.0.1:1",
        HTTPS_PROXY="http://127.0.0.1:1",
        GF_SERVER_HTTP_ADDR="127.0.0.1",
        GF_SERVER_HTTP_PORT=server.rsplit(":", 1)[1],
        GF_SERVER_ROOT_URL=server,
        GF_PATHS_DATA=str(temp / "data"),
        GF_PATHS_LOGS=str(temp / "logs"),
        GF_PATHS_PLUGINS=str(temp / "plugins"),
        GF_PATHS_BUNDLED_PLUGINS=str(bundled[0].parent.parent),
        GF_PATHS_PROVISIONING=str(provision),
        GF_ANALYTICS_REPORTING_ENABLED="false",
        GF_ANALYTICS_CHECK_FOR_UPDATES="false",
        GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES="false",
        GF_PLUGINS_PREINSTALL_DISABLED="true",
        GF_PLUGINS_PLUGIN_ADMIN_ENABLED="false",
        GF_PLUGINS_PUBLIC_KEY_RETRIEVAL_DISABLED="true",
        GF_UNIFIED_ALERTING_ENABLED="false",
        GF_SMTP_ENABLED="false",
        GF_USERS_ALLOW_SIGN_UP="false",
        GF_AUTH_ANONYMOUS_ENABLED="false",
        GF_SECURITY_ADMIN_USER="fixture",
        GF_SECURITY_ADMIN_PASSWORD=secrets.token_urlsafe(34),
        GF_LOG_MODE="console",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Basic "
        + base64.b64encode(("fixture:" + env["GF_SECURITY_ADMIN_PASSWORD"]).encode()).decode(),
    }

    def request(endpoint, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(server + endpoint, data=data, headers=headers)
        with opener.open(req, timeout=15) as response:
            return json.load(response)

    with process([binary, "server", "--homepath", home], temp / "grafana.log", env=env) as proc:
        for i in range(150):
            require(proc.poll() is None, "Grafana exited before dashboard readiness")
            try:
                status = request("/api/health")
                view = request(
                    "/apis/dashboard.grafana.app/v1/namespaces/default/dashboards/" + dashboard["uid"]
                )
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise ValueError("Grafana did not serve the provisioned dashboard")
        require(
            status["database"] == "ok" and status["version"].startswith("13.4.1"), "Grafana version or DB"
        )
        panels = view["spec"]["panels"]
        retrieved = [target["expr"] for panel in panels for target in panel["targets"]]
        require(retrieved == expressions and len(panels) == len(dashboard["panels"]), "dashboard readback")
        for _ in range(12):
            try:
                if request("/api/datasources/uid/" + uid + "/health").get("status") == "OK":
                    break
            except OSError:
                time.sleep(0.5)
        frames = []
        for expr in retrieved:
            now = int(time.time() * 1000)
            q = dict(
                refId="A",
                datasource=dict(type="prometheus", uid=uid),
                expr=expr,
                instant=True,
                range=False,
                format="time_series",
                intervalMs=1000,
                maxDataPoints=30,
            )
            r = request("/api/ds/query", {"queries": [q], "from": str(now - 30000), "to": str(now)})[
                "results"
            ]["A"]
            require(
                not r.get("error")
                and r["frames"]
                and any(f.get("data", {}).get("values") and f["data"]["values"][0] for f in r["frames"]),
                "no data via Grafana",
            )
            frames.append(len(r["frames"]))
        return dict(
            version=status["version"],
            dashboard=dashboard["uid"],
            panels=len(panels),
            frames=frames,
            definition_matched=True,
            interface="server API",
            package=URL,
            sha256=CHECKSUM,
        )


def run(folder, stage):
    temp = (Path("private/v3") / ("monitor-" + os.environ["SLURM_JOB_ID"])).resolve()
    temp.mkdir(exist_ok=False)
    root = temp / "runtime"
    unpack(root)
    # Small private previews let the reviewer inspect both page layouts without redoing the study.
    prior = load(path("report_update") / "receipt.json")["id"]
    rendered = Path("private/v3") / ("validator-" + prior) / "cyberguard_v3_report.pdf"
    pp = rendered.parent / "userland/usr/bin/pdftoppm"
    if pp.is_file() and rendered.exists():
        env = dict(os.environ, LD_LIBRARY_PATH=str(pp.parent.parent.absolute() / "lib/x86_64-linux-gnu"))
        for kind, pdf in (("word", rendered), ("pdf", path("report_update") / rendered.name)):
            subprocess.run(
                [pp, "-scale-to", "380", "-png", pdf, temp / kind], env=env, check=True, timeout=70
            )
    require(any((root / "usr/share/grafana/public/emails").glob("*.html")), "Grafana templates")
    checks = monitor(root, temp, dashboard)
    dump(folder / "monitoring.json", checks)
    print("Validated dashboard", checks, flush=True)
    rerun = path("report_update")
    outputs = load(rerun / "receipt.json")["outputs"]
    for name, h in outputs.items():
        if name in ("job.sbatch", "request.json", "render_check.json", "source.zip"):
            continue
        p = Path("docs/v3/results.md") if name == "results.md" else Path("reports/v3") / name
        require(sha(p) == h, "installed report drift")
    env = dict(os.environ, RUFF_CACHE_DIR=str(temp / "ruff"))
    for i, args in enumerate(
        (
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"],
            [sys.executable, "-B", "-m", "unittest", "-v", "v3.test_v3", "v3.test_contracts"],
            ["private/v3/packages/bin/ruff", "check", "v3", "cyberguard", "tests", "run.py"],
        )
    ):
        p = subprocess.run(args, capture_output=True, timeout=240, env=env, text=True)
        text = p.stdout + p.stderr
        (folder / f"validation{i}.txt").write_text(text)
        print(text[-480:], flush=True)
        require(not p.returncode and "skipped=" not in text, "tests")
    return dict(validated=True, checks=checks, reports_verified=True)
