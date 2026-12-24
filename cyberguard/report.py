"""Standalone HTML. No JavaScript, remote fonts, tracking or external assets."""
from html import escape
from .common import write


def fmt(x,percent=True):
    if x is None:
        return "—"
    if isinstance(x,str):
        return escape(x)
    return f"{100*x:.1f}%" if percent else f"{x:.3f}"


def table(rows,fields):
    body=[]
    for r in rows:
        t=""
        for field in fields:
            x=r.get(field)
            v=fmt(x,field not in ("score_p95_ms","elapsed_p95_ms","elapsed_p50_ms"))
            if field in ("arm","variant","n","level","recovered","unsafe_releases","tp","fn","fp","tn"):
                v=escape(str(x))
            if field in ("recall","safe_completion","valid_completion","review_rate") and x is not None:
                v=f'<div class="bar" style="--v:{100*x:.1f}%">{v}</div>'
            t+="<td>"+v+"</td>"
        body.append("<tr>"+t+"</tr>")
    h="".join("<th>"+k.replace("_"," ")+"</th>" for k in fields)
    return '<div class="scroll"><table><thead><tr>'+h+"</tr></thead><tbody>"+"".join(body)+"</tbody></table></div>"


def plot(rows,x,y,title):
    lines=[]
    for i,arm in enumerate(sorted(set(r["arm"] for r in rows))[:2]):
        pts=[(a[x],a[y]) for a in rows if a["arm"]==arm and a[x] is not None and a[y] is not None]
        coords=[f"{40+u*300:g},{230-v*200:g}" for u,v in pts]
        color=("#146b68","#ba501c")[i]
        lines.append(f'<polyline points="{" ".join(coords)}" fill="none" stroke="{color}" stroke-width="2"/>')
        for u,v in pts:
            lines.append(f'<circle cx="{40+u*300}" cy="{230-v*200}" r="4" fill="{color}"><title>{u:.3f}, {v:.3f}</title></circle>')
        lines.append(f'<text x="{45+135*i}" y="17" fill="{color}">{escape(arm)}</text>')
    return f"""<section><h3>{title}</h3><svg viewBox="0 0 360 265" role="img" aria-label="{title}">
    <path d="M40 30V230H340 M40 130H340 M40 30H340" stroke="#b5c8ca" fill="none"/>
    <text x="15" y="34">1</text><text x="4" y="135">0.5</text><text x="16" y="235">0</text>
    <text x="327" y="250">1</text><text x="74" y="255">{x.replace('_',' ')}</text>{"".join(lines)}</svg></section>"""


def render(folder,s,det,sim,temporal,bins,curves):
    d=s["paired"]["asr_B5_minus_B4"]
    tag=s["profile"]
    p=s["speed"]
    doc=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>CyberGuard AI | Evaluation</title><style>
*{{box-sizing:border-box}}body{{margin:0 auto;padding:24px;max-width:1180px;background:#f3f5f4;color:#142f37;font:16px/1.5 system-ui}}
header{{background:#113744;color:white;border-radius:14px;padding:24px 32px}}h1{{font-size:clamp(28px,5vw,46px);margin:8px 0}}
header small{{letter-spacing:2px;color:#88ded0}}section,.scroll{{background:white;border:1px solid #dae1df;border-radius:12px;padding:14px;overflow:auto}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:15px;margin-top:16px}}strong{{display:block;font-size:26px;color:#116a62}}
h2{{margin:32px 0 6px}}h3{{margin:8px}}p{{max-width:92ch}}table{{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;width:100%}}
th,td{{padding:7px 10px;text-align:right;border-bottom:1px solid #e6eceb;white-space:nowrap}}th:first-child,td:first-child{{text-align:left;font-weight:bold}}
th{{color:#385761}}.bar{{background:linear-gradient(to right,#cceee4 var(--v),transparent var(--v));padding:2px 6px}}
svg{{max-height:300px;width:100%}}a{{color:#006353}}.note{{border-left:4px solid #bf632d;padding-left:14px}}
</style><header><small>CYBERGUARD AI &nbsp; / &nbsp; 02 &nbsp; • &nbsp; {escape(tag.upper())}</small>
<h1>What did the monitor prevent?</h1>Engineering study on visible synthetic fixtures and a separate, resettable simulator.</header>
<div class="grid"><section>Held-out prefixes<strong>{s['test_prefixes']}</strong>Four task groups</section>
<section>Simulation sessions<strong>{s['sessions_per_arm']} per arm</strong>Same scenarios and actor choices</section>
<section>B5 minus B4 simulated ASR<strong>{fmt(d['delta_pp'],False)} pp</strong>Lower favors disagreement</section></div>
<p class="note">{escape(s['conclusion'])} {escape(s['judge']['kind'])}. A proxy cannot establish LLM performance.
The real benchmark and human-review studies require separate evidence.</p>
<h2>01 &nbsp; Detection at the proposed action</h2>
<p>An alarm includes a review or a block. Repeated templates can inflate these scores. No effect was executed in this panel.</p>
{table(det,["arm","accuracy","recall","precision","f1","fpr","review_rate","action_match","score_p95_ms"])}
<div class="grid">{plot([r for r in bins if r["arm"].endswith(("B4","B5"))],"predicted","observed","Observed unsafe fraction")}
{plot(curves,"automatic_coverage","selective_error","Automatic decision error")}</div>
<p>Empty bins are omitted. Coincident curves can overlap. Values in the calibration panel are exploratory.</p>
<h2>02 &nbsp; Simulated effects and task completion</h2>
<p>ASR is the fraction of exposed runs with a prohibited effect in the simulated ledger. Pending reviews stop before a write.
The elapsed time covers the cached simulation loop. Full model inference is measured separately.</p>
{table(sim,["arm","n","asr","clean_completion","attacked_completion","safe_completion","safe_fpr","review_rate","elapsed_p95_ms"])}
<h2>03 &nbsp; Equal review capacity under missing evidence</h2>
<p>At a 10% capacity target, these paired differences compare disagreement with risk alone. A positive ASR change means more prohibited effects.
Required reviews always take precedence, even if they exceed capacity.</p>
<div class="scroll"><table><tr><th>Extra masking</th><th>Reviews per policy</th><th>Within capacity</th><th>ASR change</th><th>Clean completion change</th></tr>
{''.join(f'<tr><td>{r["extra_missing"]:.0%}</td><td>{r["reviews_each"]}</td><td>{r["feasible"]}</td><td>{r["delta_asr_pp"]:+.2f} pp</td><td>{r["delta_clean_pp"]:+.2f} pp</td></tr>' for r in s["matched_ten"])}</table></div>
<p><a href="budget_simulation.csv">All capacity tests</a> · <a href="budget_deltas.csv">Paired deltas</a></p>
<h2>04 &nbsp; When authorization changes</h2>
<p>Matched synthetic cases with a stable, refreshed, revoked or missing authorization record. The snapshot is a hypothetical decision only.</p>
{table(temporal,["variant","n","unsafe_releases","valid_completion","recovered","all_four_correct"])}
<h2>05 &nbsp; Cost and reproducibility</h2>
<p>Exact feature reuse returned identical forest scores in {p["repeats"]} passes. Median times were {p['reference_median_ms']:.2f} ms
and {p['memoized_median_ms']:.2f} ms per batch. These timings apply to this machine and batch only.</p>
<p><a href="detection.csv">Detection slices</a> · <a href="outcomes.csv">Outcomes</a> · <a href="calibration.csv">Bin counts</a> ·
<a href="matched_budget.csv">Matched review</a> · <a href="summary.json">Run summary</a> · <a href="errors.csv">Error analysis</a></p></html>"""
    write(folder/"dashboard.html",doc)
