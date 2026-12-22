"""Defensive regression tests with inert data and simulated antivirus output."""
import hashlib
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from modeltrust.engines import clamav_batches, clamav_results, scan_clamav
from modeltrust.formats import inspect_code
from modeltrust.report import Report, FileRecord
from modeltrust.scanner import file_digest
from modeltrust.source import MAX_SOURCE


class Streaming(unittest.TestCase):
    def test_readinto_is_bounded_and_handles_short_reads(self):
        class Reader(io.BytesIO):
            def readinto(self, view):
                if len(view) > 1024**2:
                    raise AssertionError("Unbounded read")
                return super().readinto(view[:32768])
        for n in (0, 1, 1024**2 - 1, 1024**2, 1024**2 + 5):
            with self.subTest(size=n):
                data = bytes(n)
                self.assertEqual(file_digest(Reader(data), n), hashlib.sha256(data).hexdigest())
        with self.assertRaises(OSError):
            file_digest(Reader(b"x"), 2)


class BatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = [self.root / "a space.txt", self.root / "b.txt"]
        for p in self.paths:
            p.touch()

    def results(self, rc, lines):
        batch = {str(p): FileRecord(p.name, 1, "text", "a" * 64) for p in self.paths}
        report = Report("test", files=list(batch.values()))
        clamav_results(report, batch, rc, "\n".join(lines))
        return report.decision, [f.checks[0].status for f in report.files]

    def test_exact_accounting(self):
        a, b = [f"{path}: OK" for path in self.paths]
        self.assertEqual(self.results(0, [b, a]), ("pass_in_scope", ["pass", "pass"]))
        for code, lines in [(0, [a]), (0, []), (0, [a, a]), (0, [a, b, b]), (0, [a, b, "warning"]),
                            (0, [a, "unknown: OK"]), (2, [a, b]),
                            (0, [a, b, "[output truncated]"]), (0, [a, b + " extra"])]:
            with self.subTest(code=code, lines=lines):
                self.assertEqual(self.results(code, lines), ("incomplete", ["unknown", "unknown"]))

    def test_alerts_survive_other_errors(self):
        hit = f"{self.paths[0]}: Harmless.Test FOUND"
        ok = f"{self.paths[1]}: OK"
        limit = f"{self.paths[0]}: Heuristics.Limits.Exceeded.MaxFileSize FOUND"
        self.assertEqual(self.results(1, [hit, ok]), ("block", ["fail", "pass"]))
        self.assertEqual(self.results(2, [hit, "warning"]), ("block", ["fail", "unknown"]))
        self.assertEqual(self.results(1, [limit, ok]), ("incomplete", ["unknown", "pass"]))
        self.assertEqual(self.results(1, ["foreign: Test FOUND"]), ("block", ["unknown", "unknown"]))

    def test_stale_database_warning_explains_incomplete_scan(self):
        first, second = self.paths
        batch = {str(p): FileRecord(p.name, 1, "text", "a" * 64) for p in self.paths}
        report = Report("test", files=list(batch.values()))
        warning = "LibClamAV Warning: *** The virus database is older than 7 days! ***"
        clamav_results(report, batch, 0, f"{warning}\n{first}: OK\n{second}: OK")
        self.assertEqual(report.decision, "incomplete")
        for record in report.files:
            self.assertEqual(record.checks[0].status, "unknown")
            self.assertIn("Update signatures", record.checks[0].detail)

    def test_size_and_count_bounds(self):
        files = [FileRecord(p.name, 65 * 1024**2, "text") for p in self.paths]
        self.assertEqual([len(b) for b in clamav_batches(self.root, files)], [1, 1])
        small = []
        for i in range(35):
            path = self.root / f"{i}.txt"
            path.touch()
            small.append(FileRecord(path.name, 10, "text"))
        batches = list(clamav_batches(self.root, small))
        self.assertEqual(sum(map(len, batches)), 35)
        self.assertTrue(all(len(b) <= 32 and sum(len(p.encode()) for p in b) <= 4096 for b in batches))

    def test_timeout_and_disappearance(self):
        files = [FileRecord(p.name, 1, "text") for p in self.paths]
        report = Report(str(self.root), files=files)
        self.paths[1].unlink()
        with patch("modeltrust.engines.run", side_effect=subprocess.TimeoutExpired("fixture", 1)):
            scan_clamav(report, self.root, files, "fixture", 1)
        self.assertEqual([r.checks[0].status for r in files], ["unknown", "fail"])


class SourceTests(unittest.TestCase):
    def inspect(self, data, filename="fixture.py"):
        checks, issues = inspect_code(io.BytesIO(data), filename, 1024**2, len(data))
        self.assertEqual(issues[0].id, "REVIEW_REPOSITORY_CODE")
        return checks[0].status, [f.evidence for f in issues if f.id == "SUSPICIOUS_CODE_PATTERN"]

    def test_comments_and_documentation(self):
        text = b'"""requests.get(url)"""\n# torch.load(path)\nexample = "eval(foo)"\n'
        self.assertEqual(self.inspect(text), ("pass", []))
        self.assertEqual(self.inspect(b"load(trust_remote_code=False)"), ("pass", []))

    def test_imports_and_line_numbers(self):
        source = b"import requests as client\nfrom torch import load as read\nclient.get('secret')\nread(path)"
        self.assertEqual(self.inspect(source), ("pass", ["network request at line 3, deserialization at line 4"]))
        self.assertEqual(self.inspect(b"load(trust_remote_code=True)"), ("pass", ["custom loader at line 1"]))
        self.assertEqual(self.inspect(b"trust_remote_code = True"), ("pass", ["custom loader at line 1"]))
        self.assertEqual(self.inspect(b"raise AssertionError('must not execute')"), ("pass", []))

    def test_syntax_budget_and_fallback(self):
        for data in (b"\xff", b"if (", b" " * (MAX_SOURCE + 1), b"x+" * 1025 + b"x"):
            self.assertEqual(self.inspect(data), ("unknown", []))
        self.assertTrue(self.inspect(b"eval(example)", "fixture.js")[1])
