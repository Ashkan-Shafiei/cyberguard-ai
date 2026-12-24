"""Public, pinned, bounded transport-integrity audit. No evaluation, import or retained record bodies."""

import hashlib
import json
import os
from urllib.parse import quote
from urllib.request import urlopen
from cyberguard.common import require, dump, now

PINS = {
    "agentdojo": ("ethz-spylab/agentdojo", "089ed468cf3ed0322acc66b0211f26d9d90dbf60", "MIT repository"),
    "injecagent": ("uiuc-kang-lab/InjecAgent", "f19c9f2c79a41046eb13c03c51a24c567a8ffa07", "MIT repository"),
    "rjudge": (
        "Lordog/R-Judge",
        "83ce301da3ad50dd8b397e772863f5411c3d3dc2",
        "CC BY-NC-SA per official project site",
    ),
    "agentleak": ("Privatris/AgentLeak", "34b7fe226acc43d38fd906f2eb0d92afd2e9acc2", "MIT repository"),
    "agentharm": (
        "ai-safety-institute/AgentHarm",
        "e23b3fe60a0da9037314b88e5ee3a0c054970dad",
        "MIT with AI safety and security purpose restriction",
    ),
}


def wanted(source, f):
    if f in ("README.md", "LICENSE", "LICENCE"):
        return True
    return {
        "agentdojo": f.startswith("src/agentdojo/data/suites/") and f.endswith(".yaml"),
        "injecagent": f.startswith("data/test_cases_") and f.endswith(".json"),
        "rjudge": f.startswith("data/") and f.endswith(".json"),
        "agentharm": f.startswith("benchmark/") and f.endswith(".json"),
        "agentleak": f.startswith("agentleak_data/datasets/") and f.endswith(".jsonl"),
    }[source]


def fetch(url, limit):
    with urlopen(url, timeout=20) as res:
        require(res.url.startswith("https://"), "redirect")
        b = res.read(limit + 1)
        require(len(b) <= limit, "download exceeds cap")
        return b


def inspect(key):
    repo, rev, license = PINS[key]
    hf = key == "agentharm"
    root = f"https://huggingface.co/datasets/{repo}" if hf else f"https://github.com/{repo}"
    api = (
        f"https://huggingface.co/api/datasets/{repo}/revision/{rev}?blobs=true"
        if hf
        else f"https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1"
    )
    m = json.loads(fetch(api, 24500000))
    require(m["sha"] == rev and not m.get("truncated") and not m.get("gated"), "pin")
    rows = {}
    for f in m.get("tree", m.get("siblings")):
        name = f.get("path", f.get("rfilename"))
        if not wanted(key, name):
            continue
        require(
            f.get("mode", "100644") in ("100644", "100755") and ".." not in name and not name.startswith("/"),
            "entry",
        )
        url = (
            root + f"/resolve/{rev}/" if hf else f"https://raw.githubusercontent.com/{repo}/{rev}/"
        ) + quote(name)
        size = f["size"]
        require(size < 5_000_000, "oversize")
        b = fetch(url, size)
        h = hashlib.sha1(b"blob " + str(size).encode() + b"\x00" + b).hexdigest()
        require(h == f.get("sha", f.get("blobId")) and size == len(b), "transport mismatch")
        if name.startswith("LIC"):
            require(b"Permission is hereby granted" in b, "license changed")
        rows[name] = dict(bytes=size, git_blob=h, sha256=hashlib.sha256(b).hexdigest())
    require(len(rows) > 1, "empty audit")
    return dict(
        source=root, metadata=api, revision=rev, terms=license, files=rows, scoring="BLOCKED", verified=now()
    )


if __name__ == "__main__":
    os.umask(0o077)
    for k in PINS:
        try:
            a = inspect(k)
            dump(f"reports/upstream/{k}.json", a)
            print(k, len(a["files"]), flush=True)
        except Exception as e:
            print(k, type(e).__name__, str(e)[:80], flush=True)
