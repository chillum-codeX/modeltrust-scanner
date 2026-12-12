import io
import json
import os
import pickle
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from modeltrust.cli import main
from modeltrust.formats import parse_safetensors
from modeltrust.hub import scan_huggingface
from modeltrust.integrity import verify_manifest
from modeltrust.scanner import ScanOptions, Scanner


def tensor(data=b"\x00\x00\x00\x00", offsets=None):
    header = {"weight": {"dtype": "F32", "shape": [1], "data_offsets": offsets or [0, 4]}}
    b = json.dumps(header).encode()
    return struct.pack("<Q", len(b)) + b + data


class ScanTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.scanner = Scanner(ScanOptions(modelscan=False, antivirus=False))

    def test_valid_safetensors_is_hashed_and_behavior_remains_unknown(self):
        (self.root / "model.safetensors").write_bytes(tensor())
        report = self.scanner.scan(self.root)
        self.assertEqual(report.files[0].kind, "safetensors")
        self.assertEqual(len(report.files[0].sha256), 64)
        self.assertTrue(any(c.name=="safetensors_structure" and c.status=="pass" for c in report.files[0].checks))
        self.assertEqual(report.decision, "pass_in_scope")
        self.assertTrue(any(c.name == "behavioral_backdoor" for c in report.checks))

    def test_bad_safetensors_offsets_are_blocked(self):
        (self.root / "model.safetensors").write_bytes(tensor(offsets=[2, 6]))
        report = self.scanner.scan(self.root)
        self.assertEqual(report.decision, "block")
        self.assertIn("INVALID_SAFETENSORS", [f.id for f in report.findings])

    def test_duplicate_header_key_rejected(self):
        h = b'{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"w":{}}'
        payload = struct.pack("<Q", len(h)) + h + b"\0" * 4
        checks, findings = parse_safetensors(io.BytesIO(payload), len(payload), "x.safetensors", 1024)
        self.assertEqual(checks[0].status, "fail")
        self.assertTrue(findings)

    def test_pickle_code_execution_not_triggered(self):
        marker = self.root / "executed"
        class Attack:
            def __reduce__(self):
                return (os.system, (f"touch {marker}",))
        (self.root / "model.pkl").write_bytes(pickle.dumps(Attack()))
        report = self.scanner.scan(self.root)
        self.assertFalse(marker.exists())
        self.assertEqual(report.decision, "block")
        self.assertIn("DANGEROUS_PICKLE_GLOBAL", [f.id for f in report.findings])

    def test_archive_pickle_and_path_traversal(self):
        path = self.root / "model.pt"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("../escape", "bad")
            z.writestr("weights/data.pkl", pickle.dumps({"a": 1}))
        report = self.scanner.scan(path)
        self.assertEqual(report.decision, "block")
        self.assertIn("ARCHIVE_PATH_TRAVERSAL", [f.id for f in report.findings])
        self.assertIn("UNSAFE_SERIALIZATION", [f.id for f in report.findings])
        self.assertFalse((self.root.parent / "escape").exists())

    def test_symlink_not_read(self):
        outside = self.root.parent / (self.root.name + "-outside")
        outside.write_text("private")
        self.addCleanup(outside.unlink)
        try:
            (self.root / "link").symlink_to(outside)
        except OSError as exc:
            if getattr(exc,"winerror",None)==1314:
                self.skipTest("Windows account lacks symlink creation privilege")
            raise
        report = self.scanner.scan(self.root)
        self.assertIn("SYMLINK", [f.id for f in report.findings])
        self.assertFalse(any(r.path == "link" and r.sha256 for r in report.files))

    def test_link_metadata_rejected_before_open(self):
        import stat
        from types import SimpleNamespace
        path = self.root / "link"
        with patch.object(Path, "lstat", return_value=SimpleNamespace(st_mode=stat.S_IFLNK)), patch("os.open") as opened:
            record, findings, identity = self.scanner._file((path, "link"))
        opened.assert_not_called()
        self.assertEqual([x.id for x in findings], ["SYMLINK"])
        self.assertIsNone(record.sha256)
        self.assertIsNone(identity)

    def test_large_file_not_mistaken_for_success(self):
        (self.root / "model.safetensors").write_bytes(tensor())
        report = Scanner(ScanOptions(max_file_bytes=5, modelscan=False, antivirus=False)).scan(self.root)
        self.assertEqual(report.decision, "incomplete")
        self.assertIsNone(report.files[0].sha256)

    def test_unknown_format_not_mistaken_for_safe(self):
        (self.root / "model.gguf").write_bytes(b"GGUF" + b"\x00" * 12)
        report = self.scanner.scan(self.root)
        self.assertTrue(any(c.status=="unknown" for c in report.files[0].checks))
        self.assertEqual(report.decision, "incomplete")

    def test_cli_outputs_json_and_markdown(self):
        (self.root / "model.safetensors").write_bytes(tensor())
        out = self.root.parent / (self.root.name + "-report.json")
        md = self.root.parent / (self.root.name + "-report.md")
        self.addCleanup(out.unlink)
        self.addCleanup(md.unlink)
        rc = main(["scan", str(self.root), "--json", str(out), "--markdown", str(md),
                   "--no-modelscan", "--no-antivirus"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.read_text())["decision"], "pass_in_scope")
        self.assertIn("behavioral_backdoor", md.read_text())

    def test_trusted_manifest_mismatch_blocks(self):
        (self.root / "model.safetensors").write_bytes(tensor())
        manifest = self.root.parent / (self.root.name + "-trusted.json")
        self.addCleanup(manifest.unlink)
        manifest.write_text(json.dumps({"files": {"model.safetensors": "0" * 64}}))
        report = self.scanner.scan(self.root)
        verify_manifest(report, manifest)
        self.assertEqual(report.decision, "block")
        self.assertIn("HASH_MISMATCH", [f.id for f in report.findings])

    def test_manifest_does_not_ignore_unlisted_file(self):
        (self.root / "model.safetensors").write_bytes(tensor())
        (self.root / "extra.txt").write_text("unexpected")
        report = self.scanner.scan(self.root)
        manifest = self.root.parent / (self.root.name + "-trusted.json")
        self.addCleanup(manifest.unlink)
        manifest.write_text(json.dumps({"files": {
            "model.safetensors": next(r.sha256 for r in report.files if r.path == "model.safetensors")}}))
        verify_manifest(report, manifest)
        self.assertTrue(any(c.name == "trusted_manifest" and c.status == "fail" for c in report.checks))

    def test_hub_preflight_refuses_budget_before_download(self):
        import sys
        from types import SimpleNamespace
        class FakeApi:
            def model_info(self, **kwargs):
                return SimpleNamespace(sha="a" * 40,
                    siblings=[SimpleNamespace(rfilename="model.safetensors", size=10_000)])
        download = unittest.mock.Mock()
        with patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(HfApi=FakeApi,
                                                                  snapshot_download=download)}):
            report = scan_huggingface("owner/model", self.root / "quarantine", max_download_bytes=100)
        self.assertEqual(report.decision, "incomplete")
        download.assert_not_called()

    def test_hub_resolves_commit_and_checks_completeness(self):
        import sys
        from types import SimpleNamespace
        data = tensor()
        target = self.root / "quarantine"
        class FakeApi:
            def model_info(self, **kwargs):
                return SimpleNamespace(sha="a" * 40,
                    siblings=[SimpleNamespace(rfilename="model.safetensors", size=len(data))])
        def download(**kwargs):
            self.assertEqual(kwargs["revision"], "a" * 40)
            Path(kwargs["local_dir"], "model.safetensors").write_bytes(data)
            return kwargs["local_dir"]
        with patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(HfApi=FakeApi,
                                                                  snapshot_download=download)}):
            report = scan_huggingface("owner/model", target, scanner=self.scanner)
        self.assertEqual(report.revision, "a" * 40)
        self.assertTrue(any(c.name == "download_completeness" and c.status == "pass" for c in report.checks))


if __name__ == "__main__":
    unittest.main()
