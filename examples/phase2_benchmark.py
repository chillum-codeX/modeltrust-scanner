"""Local Phase 2 benchmarks. Uses disposable zero-filled files or an existing snapshot."""
import argparse
import json
from pathlib import Path
import struct
import tempfile
import time
import tracemalloc

from modeltrust import Scanner, ScanOptions, __version__


def measure(path, mode, policy="default"):
    scanner = Scanner(ScanOptions(mode=mode, policy=policy))
    tracemalloc.start()
    start = time.perf_counter()
    report = scanner.scan(path)
    seconds = time.perf_counter() - start
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    summary = report.to_dict()["summary"]
    print(json.dumps(dict(
        version=__version__, mode=mode, seconds=round(seconds, 3), peak_python_bytes=peak,
        bytes=summary["bytes"], hashed_bytes=summary["hashed_bytes"],
        digest=report.metadata.get("artifact_digest"), decision=report.decision,
        clamav=summary["clamav_by_outcome"], alerts=[item.id for item in report.findings],
        missing=[c.name for c in report.all_checks() if c.required and c.status != "pass"],
        batches=report.metadata.get("clamav_batches"),
    )), flush=True)


def large_files():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "synthetic.safetensors"
        for gib in (1, 4):
            size = gib * 1024**3
            payload = size - 256
            tensor = dict(shape=[payload // 4], data_offsets=[0, payload], dtype="F32")
            header = json.dumps({"w": tensor}).encode().ljust(248)
            with path.open("wb") as handle:
                handle.write(struct.pack("<Q", len(header)) + header)
                handle.truncate(size)
            measure(path, "standard")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Use a local directory instead of synthetic files")
    args = parser.parse_args()
    if args.snapshot is None:
        large_files()
    else:
        measure(args.snapshot, "standard", "safetensors-only")
