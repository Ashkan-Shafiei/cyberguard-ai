"""Run in the final CPU allocation. Bind supplemental methods and validate the release."""

import shutil
from pathlib import Path
from cyberguard.common import sha, require, memory_mib, dump
from .pipeline import result, path, plan

PINNED = {
    "v4/audit.py": "c88dd49362f2aa6379419ac0ca63b3d5534ddc7c654330364cccec5c458b4bf6",
    "v4/confirmation.py": "97ab8b1958873fbc0643a18a2391924a04c06587eb8021cd567696c934550723",
    "v4/presentation.py": "344f57bbabb086406abaa0ce85d215366c0819303ad1ba70aaa9ec9ad9299602",
    "docs/v4/precision_protocol.md": "d671aa68f848489f22540f328467bb3b41a64c16522215818e4706f0640ff8cc",
    "docs/v4/novelty.md": "df4ebec2cfb63568f37532bb722190296a23ffe3aed3d8ab647ed6ff49a97e13",
    "v3/portfolio.py": "7b0e27065d2180b4330de6e69c64ede28eff9c1840e1419d0970a402168440f8",
}


def run(d):
    require(result("repeat")["validated"] and not plan()["external_scoring"], "ineligible analysis")
    for f, h in PINNED.items():
        require(sha(f) == h, "supplement changed " + f)
        shutil.copyfile(f, d / Path(f).name)
    require(sha("v4/confirmation.py") == sha(path("repeat") / "confirmation.py"), "different pairing")
    from . import audit, presentation

    out = d / "release"
    out.mkdir()
    sensitivity = audit.run(d, out)
    require(sensitivity["slots"] == 4096 * 40 * 4 * 3 * 6, "incomplete transfer check")
    dump(d / "analysis_lock.json", {p.name: sha(p) for p in out.iterdir()})
    print("Transfer sensitivity", sensitivity, flush=True)
    render = presentation.run(out)
    require(all(sha(f) == h for f, h in PINNED.items()), "changed supplementary methods")
    inventory = {str(f.relative_to(out)): sha(f) for f in out.rglob("*") if f.is_file()}
    require(len(inventory) > 45 and all((out / f).stat().st_size > 0 for f in inventory), "partial report")
    dump(d / "release.json", inventory)
    print("Verified release", len(inventory), render, flush=True)
    return dict(
        validated=True,
        precision=sensitivity,
        render=render,
        artifacts=len(inventory),
        release_sha256=sha(d / "release.json"),
        peak_process_mib=memory_mib(),
        external="BLOCKED",
    )
