"""Verify a small offline scan using only the installed core package."""
import json
from pathlib import Path
import struct
import tempfile

from modeltrust import Scanner, ScanOptions


def run():
    header = json.dumps({"weight": {"dtype": "F32", "shape": [1],
                                    "data_offsets": [0, 4]}}).encode()
    header += b" " * (-len(header) % 8)
    scanner = Scanner(ScanOptions(mode="fast"))
    with tempfile.TemporaryDirectory() as tmp:
        original = Path(tmp) / "original"
        edited = Path(tmp) / "edited"
        for folder, value in [(original, 1.0), (edited, 2.0)]:
            folder.mkdir()
            (folder / "model.safetensors").write_bytes(
                struct.pack("<Q", len(header)) + header + struct.pack("<f", value))
        first = scanner.scan(edited)
        compared = scanner.scan(edited, reference=original)
        print("Without a reference:", first.decision)
        print("With the original:", compared.decision)
        if (first.decision, compared.decision) != ("pass_in_scope", "review"):
            raise RuntimeError("Unexpected decisions")
        if compared.metadata["reference"]["changed"] != ["model.safetensors"]:
            raise RuntimeError("Expected one changed file")


if __name__ == "__main__":
    run()
