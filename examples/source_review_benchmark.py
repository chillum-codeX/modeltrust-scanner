"""Small constructed syntax controls. All source is passed as data to the static scanner."""
import argparse
import hashlib
from importlib.metadata import distribution
import io
import json
from modeltrust import __version__
from modeltrust.formats import inspect_code

NO_CALL = (
    "# subprocess.run(example)",
    'note = "requests.get(example)"',
    '"""Use torch.load(path) with care."""',
    'help_text = "pickle.loads(data)"',
    "# trust_remote_code=True",
    'message = "os.system(example)"',
    "def evaluate(value): return value",
    "import subprocess",
    "from urllib import request",
    "def read(): return 'hello'",
    "options = dict(trust_remote_code=False)",
    "print('offline')",
)
REVIEW = (
    "import subprocess\nsubprocess.run(example)",
    "import requests\nrequests.get(example)",
    "import torch\ntorch.load(path)",
    "import pickle\npickle.loads(data)",
    "load_example(trust_remote_code=True)",
    "import os\nos.system(example)",
    "import subprocess as process\nprocess.run(example)",
    "from requests import get as fetch\nfetch(example)",
    "from torch import load as read\nread(path)",
    "from pickle import loads\nloads(data)",
    "from urllib.request import urlopen\nurlopen(example)",
    "import joblib\njoblib.load(path)",
)


def measure(cases):
    flagged = 0
    for source in cases:
        data = source.encode()
        checks, findings = inspect_code(io.BytesIO(data), "fixture.py", 65536, len(data))
        if any(c.status != "pass" for c in checks):
            raise ValueError("Incomplete syntax inspection")
        if not any(item.id == "REVIEW_REPOSITORY_CODE" for item in findings):
            raise ValueError("Missing manual review")
        flagged += any(item.id == "SUSPICIOUS_CODE_PATTERN" for item in findings)
    return dict(total=len(cases), flagged=flagged)


def installed_hub():
    # Inspect installed files as data, without importing the Hub client.
    package = distribution("huggingface-hub")
    root = package.locate_file("huggingface_hub")
    digest = hashlib.sha256()
    flagged, unknown = [], []
    paths = sorted(root.rglob("*.py"))
    for path in paths:
        name = path.relative_to(root).as_posix()
        data = path.read_bytes()
        digest.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
        checks, findings = inspect_code(io.BytesIO(data), name, 16 * 1024**2, len(data))
        if any(c.status != "pass" for c in checks):
            unknown.append(name)
        if any(f.id == "SUSPICIOUS_CODE_PATTERN" for f in findings):
            flagged.append(name)
    return dict(client=package.version, digest=digest.hexdigest(), files=len(paths),
                flagged=flagged, unknown=unknown)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installed-hub", action="store_true")
    result = dict(version=__version__, no_call=measure(NO_CALL), review=measure(REVIEW))
    if parser.parse_args().installed_hub:
        result["hub"] = installed_hub()
    print(json.dumps(result))
