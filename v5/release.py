"""Export just the research tables and draw a dependency-free comparison chart."""

from pathlib import Path
import argparse, csv, os
from .common import path, require, sha, load

ARTIFACTS = {
    "data": ["cohort.csv"],
    "trees": ["search.csv", "parameters.json"],
    "freeze": ["selection.csv", "frozen.json"],
    "evaluate": [
        "classification.csv",
        "detector_intervals.csv",
        "information_limits.csv",
        "effects.csv",
        "outcomes.csv",
        "trajectories.csv",
        "regimes.csv",
        "verdict.json",
    ],
    "repeat": ["gpu_replay.csv"],
    "verify": ["checks.json", "cpu_replay.csv"],
}


def table(file):
    with file.open(newline="") as f:
        return list(csv.DictReader(f))


def chart(folder):
    effects = table(folder / "effects.csv")
    order = dict(
        adaptive="Adaptive switch",
        switch="Switch",
        attenuated="Attenuated feedback",
        feedback="Always feedback",
        greedy="Adaptive greedy",
    )
    rows = {(r["split"], r["arm"]): r for r in effects if r["metric"] == "wrong" and r["control"] == "status"}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="494" viewBox="0 0 1000 494" role="img" aria-labelledby="title detail">',
        '<title id="title">Wrong writes compared with Status during changes in dependence</title>',
        '<desc id="detail">Points are paired differences per 100 proposals. Lines are 95% trajectory bootstrap intervals. Negative favors the listed method.</desc>',
        '<rect width="1000" height="494" rx="14" fill="#f7fafb"/>',
        '<g font-family="DejaVu Sans,Arial,sans-serif" fill="#122d43">',
    ]

    def text(x, y, label, size=16, bold=400, color="#122d43", anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" text-anchor="{anchor}" fill="{color}">{label}</text>'
        )

    def line(x, y, x2, y2, c, w=1):
        svg.append(f'<line x1="{x}" x2="{x2}" y1="{y}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>')

    text(32, 44, "How often did the controller write a wrong pair?", 26, 700)
    text(
        32,
        76,
        "Difference from Status per 100 proposals   /   Lower is better   /   95% paired intervals",
        17,
    )
    for i, (split, label) in enumerate([("drift", "Primary drift"), ("shift", "Transfer drift")]):
        x0 = 450 + 366 * i
        color = ("#08695f", "#4056a1")[i]
        text(x0 - 172, 125, label, 20, 700, color)
        for t in [-0.3, -0.2, -0.1, 0, 0.1, 0.2]:
            x = x0 + t * 510
            line(x, 146, x, 404, "#b6c8d2" if t else "#243e50", 1 if t else 2)
            text(x, 432, f"{t:.1f}", 14, 400, "#456073", "middle")
        for j, (arm, label) in enumerate(order.items()):
            r = rows[split, arm]
            y = 170 + 53 * j
            if not i:
                text(32, y + 6, label, 17, 700 if not j else 400)
            a, b, c = [float(r[k]) for k in ("low", "delta_pp", "high")]
            left, right = x0 + a * 510, x0 + c * 510
            line(left, y, right, y, color, 3)
            for x in (left, right):
                line(x, y - 6, x, y + 6, color, 2)
            svg.append(
                f'<circle cx="{x0 + b * 510}" cy="{y}" r="6.5" fill="{color}" stroke="#fff" stroke-width="1.5"/>'
            )
    text(
        32,
        471,
        "32 independent trajectories per generator   •   96 batches per trajectory   •   Four reads per batch",
        15,
        400,
        "#456073",
    )
    svg.append("</g></svg>")
    (folder / "comparison.svg").write_text("\n".join(svg) + "\n")


def export(dest):
    dest.mkdir(parents=True, exist_ok=True)
    for stage, names in ARTIFACTS.items():
        for name in names:
            src = path(stage) / name
            target = dest / name
            require(
                not target.exists() or target.read_text() == src.read_text(), "conflicting result " + name
            )
            target.write_text(src.read_text())
    chart(dest)
    names = [file for files in ARTIFACTS.values() for file in files] + ["comparison.svg"]
    (dest / "SHA256SUMS").write_text("".join(f"{sha(dest / file)}  {file}\n" for file in sorted(names)))
    check(dest)


def check(dest):
    for line in (dest / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ")
        require(Path(name).name == name and sha(dest / name) == expected, "hash mismatch")
    rows = table(dest / "outcomes.csv")
    require(len(rows) == 20 and len(table(dest / "classification.csv")) == 117, "coverage")
    for row in rows:
        n = int(row["n"])
        require(
            sum(int(row[k]) for k in ("wrong", "correct", "held")) == n and int(row["calls"]) * 10 == n,
            "accounting",
        )
    effects = table(dest / "effects.csv")
    trials = table(dest / "trajectories.csv")
    for r in effects:
        if r["split"] not in ("drift", "shift"):
            continue

        def match(x):
            return all(r[k] == x[k] for k in ("split", "arm", "control"))

        vals = [float(x[r["metric"] + "_pp"]) for x in trials if match(x)]
        require(len(vals) == 32 and abs(sum(vals) / 32 - float(r["delta_pp"])) < 1e-10, "contrast mismatch")
    require(load(dest / "verdict.json")["external"] == "BLOCKED", "evidence boundary")
    print("Validated aggregate files and paired drift contrasts")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--root", type=Path)
    args.add_argument("--output", type=Path, default=Path("reports/v5"))
    a = args.parse_args()
    if a.root:
        os.environ["CG_RUN"] = str(a.root)
        export(a.output)
    else:
        check(a.output)
