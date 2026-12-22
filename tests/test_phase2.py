"""Inert intake fixtures. Mocked AV results test routing, not malware detection."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from cryptography.hazmat.primitives import serialization as ser
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from modeltrust import Scanner, ScanOptions, verify_manifest
from modeltrust.cli import main
from modeltrust.engines import external, CLAMAV_FLAGS, CLAMAV_LIMIT
from modeltrust.integrity import manifest
from modeltrust.report import Report, FileRecord


class IntakeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "input"
        self.root.mkdir()
        self.weight = self.root / "part.safetensors"
        header = b'{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
        self.weight.write_bytes(struct.pack("<Q", len(header)) + header + bytes(4))
        self.policy = Scanner(ScanOptions(policy="safetensors-only"))
        self.fast = Scanner(ScanOptions(mode="fast"))
        self.key = Ed25519PrivateKey.generate()
        self.pub = self.base / "key.pem"
        self.pub.write_bytes(self.key.public_key().public_bytes(ser.Encoding.PEM, ser.PublicFormat.SubjectPublicKeyInfo))
        self.doc = self.base / "manifest.json"
        self.sig = self.base / "manifest.sig"
        mock = patch("modeltrust.engines.shutil.which", return_value=str(self.base / "mock"))
        mock.start()
        self.addCleanup(mock.stop)
        def engine_output(argv, timeout):
            if argv[-1] == "--version":
                return 0, "ClamAV fixture"
            return 0, "\n".join(f"{path}: OK" for path in argv[1 + len(CLAMAV_FLAGS):])
        engine = patch("modeltrust.engines.run", side_effect=engine_output)
        self.engine = engine.start()
        self.addCleanup(engine.stop)

    def sign(self):
        data = json.dumps(manifest(self.fast.scan(self.root))).encode()
        self.doc.write_bytes(data)
        self.sig.write_bytes(self.key.sign(data))

    def verified(self, scanner=None):
        result = (scanner or self.policy).scan(self.root)
        verify_manifest(result, self.doc, self.sig, self.pub)
        return result

    def test_unsigned_and_tampered(self):
        self.sign()
        self.assertEqual(self.fast.scan(self.root).decision, "pass_in_scope")
        result = self.policy.scan(self.root)
        verify_manifest(result, self.doc)
        self.assertEqual(result.decision, "incomplete")
        self.assertEqual(self.verified().decision, "pass_in_scope")
        self.sig.write_bytes(bytes(64))
        self.assertEqual(self.verified().decision, "block")
        self.sign()
        (self.root / "new.txt").write_text("added")
        self.assertEqual(self.verified().decision, "block")

    def test_no_av_no_pass(self):
        self.sign()
        for options in ({"mode": "fast"}, {"antivirus": False}):
            with self.subTest(options=options):
                scanner = Scanner(ScanOptions(policy="safetensors-only", **options))
                self.assertEqual(self.verified(scanner).decision, "incomplete")
        with patch("modeltrust.engines.shutil.which", return_value=None):
            result = self.verified()
            self.assertEqual(result.decision, "incomplete")
            self.assertEqual(result.to_dict()["summary"]["clamav_by_outcome"]["unknown"]["files"], 1)
        self.engine.side_effect = [(2, ""), (0, f"{self.weight}: OK")]
        self.assertEqual(self.verified().decision, "incomplete")

    def test_reference_data_does_not_change_candidate_requirements(self):
        reference = self.base / "reference"
        reference.mkdir()
        baseline = reference / self.weight.name
        baseline.write_bytes(self.weight.read_bytes())
        self.sign()
        result = self.policy.scan(self.root, reference=reference)
        self.assertEqual(result.decision, "incomplete")
        verify_manifest(result, self.doc, self.sig, self.pub)
        self.assertEqual(result.decision, "pass_in_scope")
        baseline.write_bytes(baseline.read_bytes()[:-4] + struct.pack("<f", 1.0))
        result = self.policy.scan(self.root, reference=reference)
        verify_manifest(result, self.doc, self.sig, self.pub)
        self.assertEqual(result.decision, "review")
        self.assertEqual(result.metadata["reference"]["changed"], [self.weight.name])
        baseline.write_bytes(b"invalid")
        result = self.policy.scan(self.root, reference=reference)
        verify_manifest(result, self.doc, self.sig, self.pub)
        self.assertEqual(result.decision, "incomplete")

    def test_policy_is_explicit(self):
        with self.assertRaises(ValueError):
            ScanOptions(policy="typo")
        self.sign()
        out = self.base / "reports"
        args = ["scan", str(self.root), "--policy", "safetensors-only", "--out", str(out)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(args), 3)
            self.assertEqual(main(args + ["--expected-manifest", str(self.doc),
                                         "--signature", str(self.sig), "--public-key", str(self.pub)]), 0)
        result = json.loads((out / "report.json").read_bytes())
        self.assertEqual(result["metadata"]["policy"], "safetensors-only")
        self.assertIn("ClamAV outcomes", (out / "report.html").read_text(encoding="utf8"))
        self.assertIn("safetensors-only", (out / "report.md").read_text(encoding="utf8"))

    def test_repository_code_and_loader_declarations(self):
        for name, content in [
            ("note.py", "# inert"), ("helper.sh", "# comment"), ("config.json", '{"auto_map":{"A":"a"}}'),
            ("config.json", '{"parts":[{"trust_remote_code":true}]}'),
            ("tokenizer_config.json", '{"inner":{"auto_map":{"A":"a"}}}'),
        ]:
            with self.subTest(name=name, content=content):
                file = self.root / name
                file.write_text(content)
                self.assertEqual(self.fast.scan(self.root).decision, "review")
                self.sign()
                self.assertEqual(self.verified().decision, "block")
                file.unlink()

    def test_restricted_formats(self):
        for name in ("unknown.dat", "native.dll", "file.pkl", "binary.bin"):
            with self.subTest(name=name):
                file = self.root / name
                file.write_bytes(b"fixture")
                self.assertIn("POLICY_FORMAT", [x.id for x in self.policy.scan(self.root).findings])
                file.unlink()

    def test_lockfiles_require_review(self):
        for name in ("requirements-dev.in", "constraints.txt", "poetry.lock", "uv.lock", "Pipfile",
                     "pdm.lock", "Pipfile.lock", "setup.cfg", "environment.yaml", "pyproject.toml",
                     "package-lock.json", "package.json", "yarn.lock", "pnpm-lock.yaml"):
            with self.subTest(name=name):
                file = self.root / name
                file.write_text("{}")
                self.sign()
                result = self.verified()
                self.assertEqual(result.decision, "review")
                self.assertEqual([x.id for x in result.findings], ["DEPENDENCIES"])
                file.unlink()

    def test_template_fingerprints(self):
        template = "{{ messages }}"
        value = template.encode()
        (self.root / "chat_template.jinja").write_bytes(value)
        (self.root / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
        self.sign()
        report = self.verified()
        self.assertEqual(report.decision, "review")
        expected = hashlib.sha256(value).hexdigest()
        self.assertEqual([r.analysis["chat_template_sha256"] for r in report.files if r.kind == "text"],
                         [expected, expected])
        key = b"tokenizer.chat_template"
        raw = struct.pack("<4sIQQQ", b"GGUF", 3, 1, 1, len(key)) + key
        raw += struct.pack("<IQ", 8, len(value)) + value + struct.pack("<Q1sIQIQ", 1, b"x", 1, 2, 0, 0)
        gguf = self.root / "tiny.gguf"
        gguf.write_bytes(raw + bytes(-len(raw) % 32) + bytes(8))
        result = self.fast.scan(gguf)
        self.assertEqual(result.decision, "review")
        self.assertEqual(result.files[0].analysis["chat_template_digests"][key.decode()], expected)
        self.assertEqual(self.policy.scan(self.root).decision, "block")

    def test_safetensors_shard_targets(self):
        index = self.root / "model.safetensors.index.json"
        (self.root / "note.txt").write_text("text")
        for data in ([], {}, {"weight_map": {}}, {"weight_map": {"w": "missing.safetensors"}},
                     {"weight_map": {"w": "note.txt"}}, {"weight_map": {"w": "../x"}}):
            with self.subTest(data=data):
                index.write_text(json.dumps(data))
                self.assertEqual(self.fast.scan(self.root).decision, "block")
        index.write_text(json.dumps({"weight_map": {"w": self.weight.name}}))
        self.sign()
        self.assertEqual(self.verified().decision, "pass_in_scope")

    def test_size_boundary(self):
        # Model the engine's routing with metadata only. Never allocate a GiB in CI.
        report = Report(str(self.root))
        for i, size in enumerate((CLAMAV_LIMIT - 1, CLAMAV_LIMIT, CLAMAV_LIMIT + 1, 4 * CLAMAV_LIMIT)):
            path = self.root / f"part{i}"
            path.touch()
            report.files.append(FileRecord(path.name, size, "safetensors", "a" * 64))
        external(report, self.root, ScanOptions())
        self.assertEqual(self.engine.call_count, 2)  # version + first file
        self.assertEqual(report.decision, "incomplete")
        buckets = report.to_dict()["summary"]["clamav_by_outcome"]
        self.assertEqual(buckets["pass"], {"files": 1, "bytes": CLAMAV_LIMIT - 1})
        self.assertEqual(buckets["unknown"], {"files": 3, "bytes": 6 * CLAMAV_LIMIT + 1})

    def test_ambiguous_engine_output(self):
        self.sign()
        for value in ("", f"warning\n{self.weight}: OK", "fixture: ERROR", "foreign: OK"):
            with self.subTest(value=value):
                self.engine.side_effect = [(0, "ClamAV fixture"), (0, value)]
                self.assertEqual(self.verified().decision, "incomplete")
