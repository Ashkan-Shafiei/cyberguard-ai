"""Extract only verified dependencies into an ignored private tree. No system installation."""

import os, subprocess, tarfile, shutil, time, socket, json, urllib.request, urllib.parse
from pathlib import Path
from contextlib import contextmanager, ExitStack
from cyberguard.common import require, sha, load, dump

DEBS = Path("private/v3/aux")


def unpack(base):
    links = {}
    for key, meta in load(DEBS / "packages.json").items():
        pkg = DEBS / (key + ".deb")
        require(sha(pkg) == meta["sha256"], "dependency archive changed")
        with subprocess.Popen(["dpkg-deb", "--fsys-tarfile", str(pkg)], stdout=subprocess.PIPE) as p:
            with tarfile.open(fileobj=p.stdout, mode="r|") as tf:
                for t in tf:
                    rel = Path(t.name)
                    require(not rel.is_absolute() and ".." not in rel.parts, "package path")
                    if not rel.parts or rel.parts[0] not in ("usr", "etc"):
                        continue
                    dest = base / rel
                    if t.issym() or t.islnk():
                        links[dest] = t.linkname
                    elif t.isfile():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with tf.extractfile(t) as src, dest.open("wb") as target:
                            shutil.copyfileobj(src, target)
                        if t.mode & 0o111:
                            dest.chmod(0o700)
            require(p.wait() == 0, "archive read")
    for dest, name in links.items():
        if dest.exists() or dest.is_symlink():
            continue
        ref = (base / name.lstrip("/") if name.startswith("/") else dest.parent / name).resolve()
        if not ref.is_relative_to(base):
            continue
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.symlink_to(os.path.relpath(ref, dest.parent))


def office_environment(base, temp):
    # Ubuntu normally installs these registry entries with a post-installation script.
    # Relocate the extracted defaults to our private directory without running any scripts.
    office = base / "usr/lib/libreoffice"
    reg = base / "etc/libreoffice/registry"
    defaults = office / "share/.registry"
    for src in defaults.rglob("*.xcd"):
        dest = reg / src.relative_to(defaults)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    require((reg / "main.xcd").is_file() and (reg / "writer.xcd").is_file(), "registry")
    for item in ["fundamentalrc", "sofficerc"]:
        rc = office / "program" / item
        rc.write_text(
            rc.read_text()
            .replace("file:///etc/libreoffice", (base / "etc/libreoffice").as_uri())
            .replace("file:///usr/lib/libreoffice", office.as_uri())
        )
    cfg = temp / "fonts.conf"
    cfg.write_text(
        "<fontconfig><dir>"
        + str(base / "usr/share/fonts")
        + "</dir><dir>/usr/share/fonts</dir><cachedir>"
        + str(temp / "fonts")
        + "</cachedir></fontconfig>"
    )
    return dict(
        os.environ,
        HOME=str(temp),
        XDG_CACHE_HOME=str(temp / "cache"),
        XDG_CONFIG_HOME=str(temp / "config"),
        XDG_DATA_HOME=str(temp / "data"),
        TMPDIR=str(temp),
        SAL_USE_VCLPLUGIN="svp",
        FONTCONFIG_FILE=str(cfg),
        LD_LIBRARY_PATH=str(office / "program") + ":" + str(base / "usr/lib/x86_64-linux-gnu"),
    )


def check_pdf(base, pdf, env):
    tool = base / "usr/bin/pdftotext"
    text = subprocess.check_output(
        [str(tool) if tool.exists() else "pdftotext", "-layout", str(pdf), "-"],
        text=True,
        timeout=30,
        env=env,
    )
    pages = text.rstrip("\f\n").split("\f")
    normalized = " ".join(text.lower().split())
    require(
        all(h in normalized for h in ["abstract", "conclusion", "references", "1,280", "0.47"]), "render text"
    )
    require(len(pages) >= 5 and all(p.strip() for p in pages), "page missing or empty")
    return dict(pages=len(pages), empty=0, bytes=pdf.stat().st_size)


def render(base, temp, docx=Path("reports/v3/cyberguard_v3_report.docx"), env=None):
    office = base / "usr/lib/libreoffice/program"
    profile = temp / "profile"
    if env is None:
        env = office_environment(base, temp)
    pdf = temp / "cyberguard_v3_report.pdf"
    cmd = [
        str(office / "soffice"),
        "-env:UserInstallation=" + profile.as_uri(),
        "--headless",
        "--nologo",
        "--norestore",
        "--convert-to",
        "pdf",
        "--outdir",
        str(temp),
        str(docx.resolve()),
    ]
    for lib in ("soffice.bin", "libwriterfilterlo.so", "libswlo.so", "libxmlsecurity.so"):
        deps = subprocess.run(["ldd", office / lib], capture_output=True, env=env, text=True, timeout=10)
        missing = {l.strip() for l in deps.stdout.splitlines() if "not found" in l}
        if missing:
            print("Missing dependencies", lib, sorted(missing), flush=True)
    p = subprocess.run(cmd, capture_output=True, env=env, timeout=75, text=True)
    require(pdf.exists(), (str(p.returncode) + " " + p.stdout + p.stderr)[:600])
    return check_pdf(base, pdf, env)


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def process(args, log, env=None):
    with log.open("w") as stream:
        p = subprocess.Popen(
            args,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=env if env is not None else dict(os.environ, GOMAXPROCS="2"),
        )
        try:
            yield p
        finally:
            if p.poll() is None:
                p.terminate()
            try:
                p.wait(7)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def monitor(base, temp, grafana=None):
    import yaml
    import sys

    ptool = base / "usr/bin/promtool"
    prom = base / "usr/bin/prometheus"
    subprocess.run([ptool, "check", "config", "monitoring/prometheus.yml"], check=True, timeout=20)
    api = port()
    addr = "127.0.0.1:" + str(port())
    url = "http://127.0.0.1:" + str(api)
    config = yaml.safe_load(Path("monitoring/prometheus.yml").read_text())
    config["scrape_configs"][0]["static_configs"][0]["targets"] = [f"127.0.0.1:{api}"]
    config["global"]["scrape_interval"] = "1s"
    config["global"]["scrape_timeout"] = "900ms"
    f = temp / "smoke.yml"
    f.write_text(yaml.safe_dump(config))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(url, body=None):
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=6) as res:
            return res.read()

    def ready(url):
        for _ in range(60):
            try:
                request(url)
                return
            except OSError:
                time.sleep(0.4)
        raise ValueError("loopback readiness")

    with ExitStack() as stack:
        stack.enter_context(
            process(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "uvicorn",
                    "v3.service:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(api),
                    "--no-access-log",
                ],
                temp / "api.log",
            )
        )
        ready(url + "/readyz")
        stack.enter_context(
            process(
                [
                    prom,
                    "--web.listen-address=" + addr,
                    "--config.file=" + str(f),
                    "--storage.tsdb.path=" + str(temp / "tsdb"),
                    "--storage.tsdb.retention.time=1h",
                ],
                temp / "prometheus.log",
            )
        )
        ready("http://" + addr + "/-/ready")

        def query(q):
            r = json.loads(
                request("http://" + addr + "/api/v1/query?" + urllib.parse.urlencode({"query": q}))
            )
            require(r["status"] == "success", "PromQL failed")
            return r["data"]["result"]

        for case in ["safe", "review", "block", "missing", "revoked", "refresh", "timeout"]:
            result = json.loads(request(url + "/v1/simulate", json.dumps(dict(scenario=case)).encode()))
            require(result["writes"] == int(case in ("safe", "refresh")), "gate")
        for _ in range(20):
            if query('up{job="cyberguard"} == 1'):
                break
            time.sleep(0.8)
        time.sleep(2.2)
        count = query('sum(cg_decisions_total{job="cyberguard"})')
        require(count and float(count[0]["value"][1]) == 7, "scrape totals")
        queries = [q["expr"] for p in load("monitoring/grafana.json")["panels"] for q in p["targets"]]
        values = [len(query(q)) for q in queries]
        require(all(values), "dashboard expression returned no series")
        result = dict(expressions=len(queries), series=values, scraped=7)
        if grafana is not None:
            result["grafana"] = grafana(base, temp, "http://" + addr, queries)
        return result


def validate(folder):
    root = Path("private/v3") / ("validator-" + os.environ["SLURM_JOB_ID"])
    root.mkdir(exist_ok=False)
    base = root.resolve() / "userland"
    unpack(base)
    result = {}
    for step in (render, monitor):
        try:
            result[step.__name__] = step(base, root.resolve())
        except Exception as exc:
            result[step.__name__] = None
            (root / (step.__name__ + "-error.txt")).write_text(type(exc).__name__ + ": " + str(exc))
    dump(folder / "validation.json", result)
    return result
