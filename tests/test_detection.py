"""Detection regression tests: pickle simulation, archives, NumPy, Keras and chat templates."""
import importlib.util
import io
import json
import pickle
import random
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

from modeltrust import ScanOptions, Scanner
from modeltrust.archives import inspect_zip
from modeltrust.pickles import classify, inspect_pickle
from modeltrust.templates import risks

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("corpus", ROOT / "benchmarks" / "corpus.py")
corpus = importlib.util.module_from_spec(spec)
spec.loader.exec_module(corpus)


def scan(path, **kw):
    return Scanner(ScanOptions(mode="fast", **kw)).scan(path)


def ids(report):
    return {f.id for f in report.findings}


class Corpus(unittest.TestCase):
    """Every malicious sample blocks and no benign sample blocks."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.samples = corpus.build(cls.dir)
        cls.reports = {s["file"]: scan(cls.dir / s["file"]) for s in cls.samples}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_malicious_samples_block(self):
        missed = [s["file"] for s in self.samples
                  if s["label"] == "malicious" and self.reports[s["file"]].decision != "block"]
        self.assertEqual(missed, [])

    def test_benign_samples_do_not_block(self):
        blocked = {s["file"]: sorted(ids(self.reports[s["file"]])) for s in self.samples
                   if s["label"] == "benign" and self.reports[s["file"]].decision == "block"}
        self.assertEqual(blocked, {})

    def test_inert_formats_pass(self):
        for name in ("b01_dict_p2.pkl", "b02_list_p0.pkl", "b13_keras_dense.keras", "b15_gguf_template.gguf",
                     "b16_tokenizer_namespace", "b17_tokenizer_template", "b18_model.safetensors",
                     "b11_clean.npy", "b12_clean.npz"):
            if name in self.reports:
                with self.subTest(name):
                    self.assertEqual(self.reports[name].decision, "pass_in_scope")

    def test_allowlisted_pickles_request_review(self):
        for name in ("b04_torch_state_dict.pkl", "b07_torch_zip.pt", "b06_legacy_torch.bin"):
            with self.subTest(name):
                self.assertEqual(self.reports[name].decision, "review")

    def test_specific_evasions_are_named(self):
        expect = {"m21_trailing_second_pickle.pkl": "MULTIPLE_PICKLES", "m22_broken_after_payload.pkl": "MALFORMED_PICKLE",
                  "m24_memo_obfuscation.pkl": "DANGEROUS_PICKLE_GLOBAL", "m16_pydoc_locate.pkl": "INDIRECT_PICKLE_CALL",
                  "m34_torch_zip_flag_bits.pt": "ZIP_FLAG_ANOMALY", "m35_torch_zip_name_mismatch.pt": "ZIP_HEADER_MISMATCH",
                  "m39_npz_object.npz": "NUMPY_OBJECT_PICKLE", "m40_keras_lambda.keras": "KERAS_LAMBDA_LAYER",
                  "m41_keras_module_function.keras": "KERAS_ARBITRARY_IMPORT",
                  "m42_keras_unsafe_toggle.keras": "KERAS_UNSAFE_FUNCTION", "m44_gguf_ssti.gguf": "TEMPLATE_INJECTION",
                  "m20_nested_pickle.pkl": "DANGEROUS_PICKLE_GLOBAL"}
        for name, finding in expect.items():
            with self.subTest(name):
                self.assertIn(finding, ids(self.reports[name]))


class Classifier(unittest.TestCase):
    def test_globals(self):
        cases = {
            ("os", "system"): "dangerous", ("posix", "system"): "dangerous", ("builtins", "getattr"): "dangerous",
            ("__builtin__", "eval"): "dangerous", ("_operator", "attrgetter"): "dangerous",
            ("torch", "hub.load_state_dict_from_url"): "dangerous", ("shlex", "os.system"): "dangerous",
            ("collections", "OrderedDict.__init__.__globals__"): "dangerous",
            ("torch.storage", "_load_from_bytes"): "dangerous", ("numpy", "load"): "dangerous",
            ("torch._utils", "_rebuild_tensor_v2"): "safe", ("torch", "BFloat16Storage"): "safe",
            ("collections", "OrderedDict"): "safe", ("copyreg", "__newobj__"): "safe",
            ("numpy._core.multiarray", "_reconstruct"): "safe", ("builtins", "set"): "safe",
            ("torch.nn.modules.linear", "Linear"): "safe", ("joblib.numpy_pickle", "NumpyArrayWrapper"): "safe",
            ("numpy.random.bit_generator", "__pyx_unpickle_SeedSequence"): "unknown",
            ("sklearn.linear_model._logistic", "LogisticRegression"): "unknown", ("logging", "getLogger"): "unknown",
        }
        for (module, name), expected in cases.items():
            with self.subTest(f"{module}.{name}"):
                self.assertEqual(classify(module, name), expected)


class Pickles(unittest.TestCase):
    def check(self, data, limit=1 << 24):
        return inspect_pickle(io.BytesIO(data), "x.pkl", limit, len(data))

    def test_ordinary_objects_parse_at_every_protocol(self):
        import collections
        import datetime
        objects = [{"a": [1, 2.5, None]}, {1, 2}, collections.OrderedDict(a=1), datetime.datetime(2020, 1, 1),
                   complex(1, 2), bytearray(b"ab"), "x" * 70000, b"bytes"]
        for obj in objects:
            for proto in range(6):
                checks, findings = self.check(pickle.dumps(obj, protocol=proto))
                with self.subTest(type(obj).__name__, proto=proto):
                    self.assertEqual(checks[0].status, "pass")
                    self.assertFalse([f for f in findings if f.severity in ("high", "critical")])

    def test_import_free_pickle_is_informational(self):
        _, findings = self.check(pickle.dumps({"x": [1, 2]}, protocol=2))
        self.assertEqual([(f.id, f.severity) for f in findings], [("UNSAFE_SERIALIZATION", "info")])

    def test_budget_exhaustion_is_incomplete(self):
        data = pickle.dumps(b"x" * 5000, protocol=4)
        checks, findings = self.check(data, limit=1000)
        self.assertEqual(checks[0].status, "unknown")
        self.assertEqual(findings[0].severity, "high")

    def test_compressed_payload(self):
        import gzip
        import lzma
        for packed in (gzip.compress(corpus.system_p2()), lzma.compress(corpus.system_p2())):
            _, findings = self.check(packed)
            self.assertIn("DANGEROUS_PICKLE_GLOBAL", {f.id for f in findings})

    def test_legacy_torch_raw_storage_is_not_trailing_data(self):
        checks, findings = self.check(corpus.legacy_torch(corpus.torch_state_dict()))
        self.assertEqual(checks[0].status, "pass")
        self.assertIn("legacy torch", checks[0].detail)
        self.assertNotIn("TRAILING_DATA", {f.id for f in findings})

    def test_codecs_bytes_are_unpacked_for_nested_pickles(self):
        inner = corpus.system_p2().decode("latin-1")
        data = (corpus.P2 + corpus.g("_pickle", "loads") + corpus.g("_codecs", "encode") + corpus.s(inner)
                + corpus.s("latin1") + b"\x86R\x85R.")
        _, findings = self.check(data)
        self.assertTrue(any("embedded" in f.message for f in findings))

    def test_build_on_imported_object(self):
        data = corpus.P2 + corpus.g("sklearn", "config") + b"}" + corpus.s("a") + b"K\x01sb."
        _, findings = self.check(data)
        self.assertIn("PICKLE_STATE_ON_GLOBAL", {f.id for f in findings})

    def test_joblib_inline_arrays(self):
        try:
            import joblib
            import numpy as np
        except ImportError:
            self.skipTest("joblib not installed")
        for obj in ({"w": np.arange(10.0), "s": np.array(["a", "bb"], dtype=object)},
                    np.zeros((3, 2), dtype=[("a", "<i4"), ("b", "<f8")])):
            buf = io.BytesIO()
            joblib.dump(obj, buf)
            checks, findings = self.check(buf.getvalue())
            self.assertEqual(checks[0].status, "pass", checks[0].detail)
            self.assertFalse([f for f in findings if f.severity in ("high", "critical")])

    def test_mutated_inputs_never_raise(self):
        rng = random.Random(3)
        seeds = [corpus.system_p2(), corpus.torch_state_dict(), pickle.dumps({"a": (1, 2)}, protocol=4),
                 corpus.legacy_torch(corpus.torch_state_dict())]
        for _ in range(1500):
            data = bytearray(rng.choice(seeds))
            for _ in range(rng.randint(1, 3)):
                if data and rng.random() < .5:
                    data[rng.randrange(len(data))] = rng.randrange(256)
                else:
                    data = data[:rng.randint(0, len(data))]
            self.check(bytes(data))


class Archives(unittest.TestCase):
    def test_deflated_torch_member_and_code(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("archive/data.pkl", corpus.torch_state_dict())
            z.writestr("archive/data/0", b"\x00" * 16)
            z.writestr("archive/code/__torch__/m.py", "def forward(self, x): return x")
        checks, findings = inspect_zip(buf, "m.pt", 1 << 24, 100)
        self.assertIn("TORCHSCRIPT_CODE", {f.id for f in findings})
        self.assertIn("pickle_opcodes", {c.name for c in checks})

    def test_npy_header_validation(self):
        with tempfile.TemporaryDirectory() as d:
            header = "{'descr': '<f4', 'fortran_order': False, 'shape': (4,), }"
            header += " " * (63 - (10 + len(header)) % 64) + "\n"
            base = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode()
            p = Path(d, "a.npy")
            p.write_bytes(base + b"\x00" * 16)
            self.assertEqual(scan(p).decision, "pass_in_scope")
            p.write_bytes(base + b"\x00" * 8)
            self.assertEqual(scan(p).decision, "block")
            p.write_bytes(base + b"\x00" * 20)
            self.assertIn("TRAILING_DATA", ids(scan(p)))
            p.write_bytes(base.replace(b"'descr'", b"'evil' ") + b"\x00" * 16)
            self.assertEqual(scan(p).decision, "block")

    def test_keras_tf_op_layer(self):
        with tempfile.TemporaryDirectory() as d:
            layer = {"class_name": "TFOpLambda", "config": {"name": "w", "function": "io.write_file"}}
            p = Path(d, "m.keras")
            corpus.keras_v3(p, [layer])
            self.assertIn("KERAS_TF_OP", ids(scan(p)))


class Templates(unittest.TestCase):
    BENIGN = [
        corpus.BENIGN_TEMPLATE, corpus.NAMESPACE_TEMPLATE,
        "{%- macro attr(L, w) -%}{{ L }}{%- endmacro -%}{{ attr('de', 1) }}",
        "{{ code | replace('_', '-') }}{{ name.split('_')[0] }}",
        "Answer the user's request. {{ messages[0]['content'] }}",
        "{{ '\\n'.join(items) }}{{ tool_calls[0].function.arguments | tojson }}",
        "{%- for m in messages %}{{ m.content.strip().split('</think>')[-1] }}{%- endfor %}",
    ]
    ATTACKS = [
        "{{ ''.__class__.__mro__[1].__subclasses__() }}",
        "{{ lipsum.__globals__['os'].popen('id').read() }}",
        "{{ (lipsum|attr('\\x5f\\x5fglobals\\x5f\\x5f'))['os'] }}",
        "{{ ()['_'*2 ~ 'class' ~ '_'*2] }}",
        "{{ joiner[['_','_','init','_','_']|join] }}",
        "{{ ('%c'|format(95))*2 }}",
        "{{ x[('%s%sclass%s%s'|format('_','_','_','_'))] }}",
        "{{ ()['__ssalc__'|reverse] }}",
        "{{ x['xxclassxx'|replace('x','_')] }}",
        "{{ self._TemplateReference__context }}",
        "{% set f = lipsum %}{{ f['_' + '_globals_' + '_'] }}",
        "{% import 'os' as os %}",
    ]

    def test_benign(self):
        for t in self.BENIGN:
            with self.subTest(t[:40]):
                self.assertEqual(risks(t), [])

    def test_attacks(self):
        for t in self.ATTACKS:
            with self.subTest(t[:40]):
                self.assertTrue(risks(t))

    def test_text_outside_code_is_ignored(self):
        self.assertEqual(risks("Never call eval( or read __globals__ in prose."), [])


if __name__ == "__main__":
    unittest.main()
