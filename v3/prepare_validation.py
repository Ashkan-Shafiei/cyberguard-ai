"""Prepare signed-index Ubuntu packages for project-local document and monitoring checks only."""

from pathlib import Path
import subprocess
import email
import hashlib
import urllib.request
import os
import concurrent.futures
from cyberguard.common import dump, require

TARGET = Path("private/v3/aux")


def candidates():
    # APT simulation and cache lookup are read-only. No package scripts or system installations.
    deps = subprocess.check_output(
        [
            "apt-get",
            "-s",
            "-o",
            "Debug::NoLocking=1",
            "--no-install-recommends",
            "install",
            "libreoffice-writer-nogui",
            "libreoffice-core-nogui",
        ],
        text=True,
    )
    # Login and RTX have different base images. Include the render and text tools explicitly.
    runtime = [
        "prometheus",
        "libhunspell-1.7-0",
        "libdconf1",
        "libxmlsec1t64-nss",
        "libgpgme11t64",
        "libgpg-error0",
        "libltdl7",
        "libxmlsec1t64",
        "libdb5.3t64",
        "libargon2-1",
        "libpixman-1-0",
        "libassuan0",
        "libicu74",
        "libxmlsec1t64-openssl",
        "libnss3",
        "libnspr4",
        "libpoppler134",
        "poppler-utils",
        "libopenjp2-7",
        "libcurl3t64-gnutls",
        "liblcms2-2",
        "libtiff6",
        "libcairo2",
        "libharfbuzz0b",
        "libgraphite2-3",
        "libfontconfig1",
        "fonts-dejavu-core",
        "libxslt1.1",
        "libxml2",
        "libboost-iostreams1.83.0",
        "libboost-filesystem1.83.0",
        "libboost-thread1.83.0",
        "libboost-date-time1.83.0",
    ]
    names = list(dict.fromkeys(runtime + [l.split()[1] for l in deps.splitlines() if l.startswith("Inst ")]))
    listing = subprocess.check_output(["apt-cache", "--no-all-versions", "show", *names], text=True)
    out = {}
    for entry in listing.split("\n\n"):
        if not entry.strip():
            continue
        row = email.message_from_string(entry)
        if row["Package"] not in names:
            continue
        filename = row["Filename"]
        require(filename.startswith("pool/") and ".." not in filename, "index path")
        out[row["Package"]] = dict(
            version=row["Version"], path=filename, sha256=row["SHA256"], size=int(row["Size"])
        )
    require(set(out) == set(names) and sum(x["size"] for x in out.values()) < 160000000, "dependency bounds")
    return out


def download(pair):
    key, meta = pair
    dest = TARGET / (key + ".deb")
    for mirror in ("archive.ubuntu.com", "security.ubuntu.com"):
        try:
            if dest.exists():
                raw = dest.read_bytes()
            else:
                with urllib.request.urlopen(
                    "https://" + mirror + "/ubuntu/" + meta["path"], timeout=18
                ) as response:
                    raw = response.read(meta["size"] + 1)
            require(
                len(raw) == meta["size"] and hashlib.sha256(raw).hexdigest() == meta["sha256"], "integrity"
            )
            if not dest.exists():
                dest.write_bytes(raw)
            return True
        except (ValueError, OSError) as exc:
            reason = type(exc).__name__ + " " + str(exc)[:65]
    print(key, reason, flush=True)
    return False


if __name__ == "__main__":
    os.umask(0o077)
    TARGET.mkdir(parents=True, exist_ok=True)
    lock = candidates()

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        ok = list(pool.map(download, lock.items()))
    print("verified", sum(ok), "of", len(lock))
    require(all(ok), "dependencies unavailable")
    dump(TARGET / "packages.json", lock)
