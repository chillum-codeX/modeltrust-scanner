"""Local-only report formats. Untrusted evidence is escaped before rendering."""
from html import escape
from pathlib import Path
import json
import re
import textwrap
from urllib.parse import quote
from .report import VERSION


def safe(v):
    s=str(v).encode("utf8","backslashreplace").decode()
    return re.sub(r"[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]", " ", s)


def html(v):
    return escape(safe(v))


def md(v):
    return re.sub(r"([\\|<>!\[\]()*#~" + chr(96) + r"])",r"\\\1",safe(v))


def checks(r):
    for c in r.checks:
        yield "Repository",c
    for f in r.files:
        for c in f.checks:
            yield f.path,c


def markdown(r):
    d=r.to_dict()["summary"]
    lines=["# ModelTrust inspection","",md(r.target),"",f"**{r.decision.upper()}**  ·  {len(r.files)} files  ·  {len(r.findings)} findings",
           "",f"Required checks passed {d['required_passed']} / {d['required_checks']}",
           "",f"Intake policy **{md(r.metadata.get('policy','default'))}**",
           "", "ClamAV outcomes by file size. Bytes are the sizes of files in each group.",
           "", "| Outcome | Files | Bytes |", "|---|---:|---:|",
           *[f"| {key} | {count['files']} | {count['bytes']} |" for key,count in d['clamav_by_outcome'].items()],
           "", "Scope applies only to the inspected bytes and enabled checks. Hidden triggers can remain undetected.",
           "", "## Findings","","| Severity | Rule | File | Reason | Evidence |","|---|---|---|---|---|"]
    for x in r.findings:
        lines.append("| "+" | ".join(map(md,(x.severity,x.id,x.file,x.message,x.evidence)))+" |")
    lines+=["","## Checks","","| File | Check | Required | Result | Detail |","|---|---|---|---|---|"]
    for p,c in checks(r):
        lines.append("| "+" | ".join(map(md,(p,c.name,c.required,c.status,c.detail)))+" |")
    lines+=["","## Inventory","","| File | Format | Bytes | SHA-256 |","|---|---|---|---|"]
    for f in r.files:
        lines.append("| "+" | ".join(map(md,(f.path,f.kind,f.size,f.sha256 or "Unavailable")))+" |")
    lines+=["","## Context","",md(json.dumps(r.metadata,sort_keys=True)),""]
    return "\n".join(lines)


def sarif(r):
    results=[]
    for x in r.findings:
        result=dict(ruleId=x.id,level="error" if x.severity in ("high","critical") else "warning",
                    message={"text":safe(x.message+" "+x.evidence)})
        result["locations"]=[{"physicalLocation":{"artifactLocation":{"uri":quote(x.file)}}}]
        results.append(result)
    for path,c in checks(r):
        if c.status=="fail" or (c.required and c.status!="pass"):
            results.append(dict(ruleId="CHECK_"+c.name.upper(),level="error",
                message={"text":safe(path+" "+c.status+" "+c.detail)}))
    return {"version":"2.1.0","runs":[{"tool":{"driver":{"name":"ModelTrust","version":VERSION}},
            "results":results,"properties":{"decision":r.decision}}]}


def dashboard(r):
    summary=r.to_dict()["summary"]
    def table(headers,rows):
        return "<div class=scroll><table><thead><tr>"+"".join("<th>"+html(h)+"</th>" for h in headers)+"</tr></thead><tbody>"+(
            "".join("<tr>"+"".join("<td>"+html(v)+"</td>" for v in row)+"</tr>" for row in rows) or
            "<tr><td colspan=6>None recorded</td></tr>")+"</tbody></table></div>"
    def section(title,headers,rows):
        return "<h2>"+title+"</h2>"+table(headers,rows)
    color={"block":"#ff957f","pass_in_scope":"#7ae2c8"}.get(r.decision,"#ffce79")
    page="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline';script-src 'unsafe-inline';base-uri 'none';form-action 'none'">
<title>ModelTrust | Inspection</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f9;color:#18314a;font:15px/1.5 system-ui,sans-serif}
main,header div{max-width:1140px;margin:auto;padding:22px}header{background:#102537;color:#f5fafc}header div{padding-block:32px}
b,th{font-size:12px;letter-spacing:1px;text-transform:uppercase}header b{color:#92d9cb}
h1{font-size:clamp(26px,5vw,46px);margin:12px 0 2px;letter-spacing:-1px}h2{font-size:19px;margin:26px 0 10px}
p,td,pre{overflow-wrap:anywhere}pre{white-space:pre-wrap;font-size:12px}article{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px}
aside,.scroll,details,input{border:1px solid #dce3e9;background:white;border-radius:10px}aside,details,input{padding:14px}aside span{font-size:27px;display:block;font-weight:650}
table{width:100%;border-collapse:collapse;text-align:left;font-size:14px}td,th{padding:12px;border-bottom:1px solid #e4e9ef;vertical-align:top;max-width:360px}th{background:#e8eff4;position:sticky;top:0}
.scroll{overflow:auto;max-height:490px}input{width:100%;font:inherit}details{margin-top:14px}summary{cursor:pointer;font-weight:bold}
@media print{.scroll{overflow:visible;max-height:none}input{display:none}tr{break-inside:avoid}header{print-color-adjust:exact}}
</style><header><div><b>ModelTrust &nbsp; / &nbsp; Artifact inspection</b>"""
    page+=f'<h1 style="color:{color}">{html(r.decision.replace("_"," ").upper())}</h1><p>{html(r.target)}</p>'
    page+=f'{html(r.metadata.get("mode","scan"))} · {html(r.revision or "local snapshot")} · {html(r.created_utc)}</div></header><main><article>'
    for label,n in [("Files",len(r.files)),("Findings",len(r.findings)),("Required passed",f"{summary['required_passed']} / {summary['required_checks']}"),("Bytes hashed",f"{summary['hashed_bytes']:,}")]:
        page+=f"<aside><b>{label}</b><span>{n}</span></aside>"
    page+='</article><p>Results apply to the checks listed below. Hidden triggers may remain undetected. Review any missing evidence before deployment.</p><input type=search placeholder="Filter rows by filename, rule, status or tensor" aria-label="Filter rows">'
    action={"block":"Quarantine this snapshot and investigate the blocking checks.",
            "incomplete":"Resolve missing required checks and rescan before promotion.",
            "review":"Compare flagged changes with the expected release before promotion.",
            "invalid":"Check the input path and confirm it contains model files.",
            "pass_in_scope":"Check that the selected scope matches your deployment policy."}[r.decision]
    page+="<p><strong>"+action+"</strong></p>"
    page+="<p>Intake policy <strong>"+html(r.metadata.get("policy","default"))+"</strong></p>"
    page+=section("ClamAV outcomes",["Result","Files","Combined file size in bytes"],
                  ((key,count["files"],count["bytes"]) for key,count in summary["clamav_by_outcome"].items()))
    page+=section("Findings",["Severity","Rule","File","Reason","Evidence"],((x.severity,x.id,x.file,x.message,x.evidence) for x in r.findings))
    ref=r.metadata.get("reference",{})
    if ref.get("tensors_changed"):
        page+=section("Changed tensors",["Tensor","Change","Previous RMS","Current RMS"],
          ((k,"Layout" if v.get("layout_changed") else "Values",str(v.get("rms_before","—"))[:12],
            str(v.get("rms_after","—"))[:12]) for k,v in ref["tensors_changed"].items()))
    page+=section("Checks",["File","Check","Scope","Result","Detail"],((p,c.name,"required" if c.required else "optional",c.status,c.detail) for p,c in checks(r)))
    if r.metadata.get("remote_inventory") and not r.files:
        page+=section("Remote inventory",["File","Declared bytes","Hub LFS SHA-256"],
            ((i["path"],i["bytes"],i["lfs_sha256"] or "Unavailable") for i in r.metadata["remote_inventory"]))
    page+=section("File inventory",["Path","Format","Bytes","SHA-256"],((f.path,f.kind,f.size,f.sha256 or "Unavailable") for f in r.files))
    pairs=[(f.path,n,x["rank"],round(x["top_energy"],5),round(x["effective_rank"],3)) for f in r.files for n,x in f.analysis.get("lora",{}).items()]
    if pairs:
        page+=section("LoRA update spectra",["File","Module","Rank","Top energy","Effective rank"],pairs)
    tensors=((f.path,k,t["dtype"],t["shape"],t.get("nonfinite","—"),str(t.get("rms","—"))[:12]) for f in r.files for k,t in f.analysis.get("tensors",{}).items())
    if any("tensors" in f.analysis for f in r.files):
        page+=section("Tensor statistics",["File","Tensor","Type","Shape","Non-finite","RMS"],tensors)
    page+='<details><summary>Run details and comparison</summary><pre>'+escape(json.dumps(r.metadata,indent=2))+'</pre></details>'
    return page+"""<p>ModelTrust """+VERSION+""" · Offline report</p></main>
<script>document.querySelector('input').addEventListener('input',e=>{const q=e.target.value.toLowerCase();for(const tr of document.querySelectorAll('tbody tr'))tr.hidden=!tr.textContent.toLowerCase().includes(q)})</script></html>"""


def pdf(r,path):
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.pagesizes import A4
    c=Canvas(str(path),pagesize=A4)
    c.setTitle("ModelTrust inspection")
    y=0
    def line(text,strong=False):
        nonlocal y
        for s in textwrap.wrap(safe(text),width=86 if strong else 99):
            if y<52:
                if y:
                    c.showPage()
                c.setFillColorRGB(.06,.15,.22)
                c.rect(0,768,596,74,fill=1,stroke=0)
                c.setFillColorRGB(1,1,1)
                c.setFont("Helvetica-Bold",15)
                c.drawString(36,800,"ModelTrust   /   Inspection")
                c.setFont("Helvetica",10)
                c.drawRightString(560,800,f"{VERSION}     |     {c.getPageNumber()}")
                y=740
            c.setFillColorRGB(.04,.39,.36) if strong else c.setFillColorRGB(.09,.19,.28)
            c.setFont("Courier-Bold" if strong else "Courier",10 if strong else 8.5)
            c.drawString(36,y,s.encode("latin1","backslashreplace").decode("latin1"))
            y-=17 if strong else 13
    line(r.decision.upper(),True)
    line(r.target+"   "+r.created_utc)
    line("Scope covers the checks listed. Hidden triggers remain possible.")
    if r.metadata.get("mode")=="preflight":
        line("Preflight only. File contents have not been scanned.")
        for item in r.metadata.get("remote_inventory",[]):
            line(item["path"]+"  "+str(item["bytes"])+" declared bytes")
    line("Findings ("+str(len(r.findings))+")",True)
    for x in r.findings:
        line(f"{x.severity.upper()} {x.id}  {x.file}  {x.message}  {x.evidence}")
    ref=r.metadata.get("reference",{})
    if ref.get("tensors_changed"):
        line("Changed tensors",True)
        for k,v in ref["tensors_changed"].items():
            line(k+"   "+("Changed layout" if v.get("layout_changed") else "Changed values"))
    line("Coverage",True)
    for p,ch in checks(r):
        line(f"{ch.status.upper()} {p} / {ch.name} {'required' if ch.required else 'optional'}   {ch.detail}")
    line("Inventory",True)
    for f in r.files:
        line(f"{f.path} {f.size} bytes {f.kind} {f.sha256 or 'unhashed'}")
    c.save()
