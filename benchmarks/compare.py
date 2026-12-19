"""Run several model scanners over a labelled corpus and tabulate their verdicts.

Each tool runs as a separate process on one sample at a time. Verdicts use two
thresholds:

* block: the tool's strongest verdict. ModelTrust exit 1, a ModelAudit issue of
  critical severity, or exit 1 from picklescan, ModelScan or fickling, which have
  a single alert level.
* alert: anything weaker that still stops a pipeline. ModelTrust exit 3 or 4 and
  ModelAudit warnings.

Any other non-zero exit is an error, and an error is not a detection.

Usage:
  python benchmarks/compare.py CORPUS_DIR [--tool NAME=COMMAND ...] [--json OUT]

COMMAND is a shell-free template; {path} is replaced with the sample path, e.g.
  --tool picklescan="picklescan -p {path}"
Without --tool, ModelTrust (from this interpreter) and any of picklescan,
modelscan, fickling and modelaudit found on PATH are used.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULTS = {
    "modeltrust": [sys.executable, "-m", "modeltrust", "scan", "{path}", "--mode", "fast"],
    "picklescan": ["picklescan", "-p", "{path}"],
    "modelscan": ["modelscan", "-p", "{path}"],
    "fickling": ["fickling", "--check-safety", "{path}"],
    "modelaudit": ["modelaudit", "scan", "{path}", "--no-cache", "--format", "json"],
}
QUIET = {"MODELAUDIT_NO_TELEMETRY": "1", "PROMPTFOO_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1"}


def verdict(tool, code, output):
    if tool == "modeltrust":
        return {0: "clean", 1: "block", 3: "alert", 4: "alert"}.get(code, "error")
    if tool == "modelaudit":
        try:
            issues = json.loads(output[output.index("{"):]).get("issues", [])
        except ValueError:
            issues = []
        levels = {str(i.get("severity", "")).lower() for i in issues}
        if "critical" in levels:
            return "block"
        if "warning" in levels:
            return "alert"
        return "clean" if code == 0 else "error"
    return {0: "clean", 1: "block"}.get(code, "error")


def run(tool, argv, path, timeout):
    cmd = [a.replace("{path}", str(path)) for a in argv]
    start = time.perf_counter()
    try:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              timeout=timeout, check=False, env={**os.environ, **QUIET})
        code = proc.returncode
        output = proc.stdout.decode("utf8", "replace")
    except subprocess.TimeoutExpired:
        code, output = "timeout", ""
    return dict(exit=code, verdict=verdict(tool, code, output), seconds=round(time.perf_counter() - start, 3))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("--tool", action="append", default=[])
    p.add_argument("--json")
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--jobs", type=int, default=4, help="samples scanned in parallel")
    a = p.parse_args(argv)
    corpus = Path(a.corpus)
    samples = json.loads((corpus / "manifest.json").read_text())
    tools = {}
    for spec in a.tool:
        name, _, cmd = spec.partition("=")
        tools[name] = shlex.split(cmd)
    if not tools:
        tools = {k: v for k, v in DEFAULTS.items() if k == "modeltrust" or shutil.which(v[0])}
    results = {name: {} for name in tools}
    jobs = [(name, cmd, sample["file"]) for sample in samples for name, cmd in tools.items()]
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
        for (name, _, file), outcome in zip(jobs, pool.map(lambda j: run(j[0], j[1], corpus / j[2], a.timeout), jobs)):
            results[name][file] = outcome
    rows = []
    mal = [x["file"] for x in samples if x["label"] == "malicious"]
    ben = [x["file"] for x in samples if x["label"] == "benign"]
    for name in tools:
        r = results[name]
        count = lambda files, *v: sum(r[f]["verdict"] in v for f in files)
        rows.append(dict(tool=name, malicious=len(mal), benign=len(ben),
                         blocked=count(mal, "block"), benign_blocked=count(ben, "block"),
                         alerted=count(mal, "block", "alert"), benign_alerted=count(ben, "block", "alert"),
                         errors=count(mal + ben, "error"),
                         seconds=round(sum(x["seconds"] for x in r.values()), 1)))
    print("| Tool | Malicious blocked | Benign blocked | Malicious blocked or alerted | Benign blocked or alerted | Errors | Seconds |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for w in rows:
        print(f"| {w['tool']} | {w['blocked']}/{w['malicious']} | {w['benign_blocked']}/{w['benign']} | "
              f"{w['alerted']}/{w['malicious']} | {w['benign_alerted']}/{w['benign']} | {w['errors']} | {w['seconds']} |")
    print()
    names = list(tools)
    print("| Sample | Label | " + " | ".join(names) + " |")
    print("| --- | --- | " + " | ".join("---" for _ in names) + " |")
    mark = {"block": "block", "alert": "alert", "clean": "–", "error": "error"}
    for x in samples:
        cells = [mark[results[n][x["file"]]["verdict"]] for n in names]
        print(f"| {x['technique']} | {x['label']} | " + " | ".join(cells) + " |")
    if a.json:
        Path(a.json).write_text(json.dumps(dict(summary=rows, samples=samples, results=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
