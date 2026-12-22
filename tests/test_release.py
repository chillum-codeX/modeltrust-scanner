"""Regression, numerical and integration tests for the release."""
import contextlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch,Mock
from urllib.request import urlopen

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization as ser

from modeltrust import ScanOptions,Scanner
from modeltrust.behavior import score
from modeltrust.cli import main
from modeltrust.hub import scan_huggingface
from modeltrust.integrity import verify_manifest,verify
from modeltrust.report import Report,FileRecord,Check
from modeltrust.render import dashboard
from modeltrust.service import make_server
from modeltrust.weights import spectrum


def put(p,x,dt="F32"):
    h=json.dumps({"layer":{"dtype":dt,"shape":[len(x)],"data_offsets":[0,len(x.tobytes())]}}).encode()
    h+=b" "*(-len(h)%8)
    p.write_bytes(struct.pack("<Q",len(h))+h+x.tobytes())


def pb(tag,val):
    assert len(val)<128
    return bytes([tag*8+2,len(val)])+val


class Release(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name)
        self.root=self.base/"input"
        self.root.mkdir()
        self.p=self.root/"w.safetensors"
        self.s=Scanner(ScanOptions(mode="deep",antivirus=False,modelscan=False))
        put(self.p,np.array([1,2,3],dtype="<f4"))

    def cli(self,*args):
        with contextlib.redirect_stdout(io.StringIO()):
            return main(["scan",str(self.root),"--no-modelscan","--no-antivirus",*map(str,args)])

    def test_original_decision_bug(self):
        self.assertEqual(self.cli(),0)
        self.assertEqual(self.cli("--strict"),3)
        code=self.root/"file.py"
        code.write_text("# review")
        self.assertEqual(self.cli(),4)
        code.unlink()
        self.p.unlink()
        self.assertEqual(self.cli(),2)
        (self.root/"other.xyz").write_bytes(b"")
        self.assertEqual(self.cli(),3)
        self.p.write_bytes(b"x")
        self.assertEqual(self.cli(),1)

    def test_individual_check_failure_has_priority(self):
        r=Report("x",files=[FileRecord("file",1,"x",checks=[Check("stability","fail","changed")])])
        self.assertEqual(r.decision,"block")

    def test_bfloat16_and_nonfinite(self):
        put(self.p,np.array([0x3F80,0x4000,0x7fc0,0x7f80],dtype="<u2"),"BF16")
        r=self.s.scan(self.root)
        stats=r.files[0].analysis["tensors"]["layer"]
        self.assertEqual((stats["mean"],stats["nonfinite"]),(1.5,2))
        self.assertEqual(r.decision,"review")
        json.dumps(r.to_dict(),allow_nan=False)

    def test_low_rank_matches_dense(self):
        rng=np.random.default_rng(42)
        for shape in ((6,16,27),(4,3,9),(2,2,2)):
            rank,x,y=shape
            a,b=rng.normal(size=(rank,x)),rng.normal(size=(y,rank))
            s=np.linalg.svd(b@a,compute_uv=False)
            obs=spectrum(np,a,b)
            self.assertAlmostEqual(obs["frobenius"],np.linalg.norm(s))
            self.assertAlmostEqual(obs["top_energy"],s[0]**2/(s@s))

    def test_changed_payload_same_shape(self):
        ref=self.base/"base"
        ref.mkdir()
        put(ref/self.p.name,np.array([1,2,4],dtype="<f4"))
        r=self.s.scan(self.root,reference=ref)
        self.assertEqual(r.decision,"review")
        self.assertIn("layer",r.metadata["reference"]["tensors_changed"])

    def test_cache_changed_content(self):
        s=Scanner(ScanOptions(mode="deep",cache=str(self.base/"cache"),modelscan=False,antivirus=False))
        s.scan(self.root)
        self.assertTrue(s.scan(self.root).files[0].analysis["cache_hit"])
        put(self.p,np.array([1,2,np.nan],dtype="<f4"))
        self.assertEqual(s.scan(self.root).decision,"review")

    def test_signed_manifest_and_tamper(self):
        key=Ed25519PrivateKey.generate()
        pub=self.base/"public.pem"
        priv=self.base/"private.pem"
        pub.write_bytes(key.public_key().public_bytes(ser.Encoding.PEM,ser.PublicFormat.SubjectPublicKeyInfo))
        priv.write_bytes(key.private_bytes(ser.Encoding.PEM,ser.PrivateFormat.PKCS8,ser.NoEncryption()))
        out=self.base/"reports"
        self.assertEqual(self.cli("--out",out,"--sign-key",priv,"--pdf",out/"report.pdf"),0)
        self.assertTrue((out/"report.pdf").read_bytes().startswith(b"%PDF"))
        verify((out/"report.json").read_bytes(),out/"report.json.sig",pub)
        inv,sig=out/"inventory.json",out/"inventory.json.sig"
        self.assertEqual(self.cli("--expected-manifest",inv,"--signature",sig,"--public-key",pub),0)
        inv.write_bytes(inv.read_bytes()+b" ")
        self.assertEqual(self.cli("--expected-manifest",inv,"--signature",sig,"--public-key",pub),1)

    def test_engine_unicode_output_and_scratch_directory(self):
        from modeltrust.engines import run
        program=("import os, tempfile; "
                 "assert os.path.samefile(tempfile.gettempdir(), os.getcwd()); "
                 "print(chr(0x1f389))")
        rc,text=run([sys.executable,"-c",program],15)
        self.assertEqual((rc,text),(0,chr(0x1f389)))

    def test_missing_scanner_and_timeout(self):
        with patch("modeltrust.engines.shutil.which",return_value=None):
            self.assertEqual(Scanner().scan(self.root).decision,"incomplete")
        with patch("modeltrust.engines.shutil.which",return_value=str(self.base/"tool")),patch(
                "modeltrust.engines.run",side_effect=OSError):
            self.assertEqual(Scanner().scan(self.root).decision,"incomplete")

    def test_clam_limits_and_alert(self):
        for res,expected in [((1,f"{self.p}: Heuristics.Limits.Exceeded FOUND"),"incomplete"),((1,f"{self.p}: demo FOUND"),"block"),((0,f"{self.p}: OK"),"pass_in_scope")]:
            with patch("modeltrust.engines.shutil.which",return_value=str(self.base/"tool")),patch(
                    "modeltrust.engines.run",return_value=res):
                self.assertEqual(Scanner().scan(self.root).decision,expected)

    def test_mutation_while_open_blocks(self):
        def change_file(*_):
            with self.p.open("ab") as other:
                other.write(b"x")
        with patch.object(self.s,"_inspect",side_effect=change_file):
            r=self.s.scan(self.p)
        self.assertEqual(r.decision,"block")
        self.assertTrue(any(c.name=="stability" and c.status=="fail" for c in r.all_checks()))

    def test_requested_engines_are_required_when_missing(self):
        (self.root/"requirements.txt").write_text("example")
        (self.root/"review.py").write_text("# example")
        (self.root/"sample.pkl").write_bytes(b"\x80\x04N.")
        rules=self.base/"rules.yml"
        rules.write_text("rules: []")
        out=self.base/"reports"
        with patch("modeltrust.engines.shutil.which",return_value=None):
            self.cli("--semgrep-rules",rules,"--osv","--modelaudit","--fickling","--out",out)
        checks=json.loads((out/"report.json").read_bytes())["checks"]
        missing={c["name"] for c in checks if c["required"] and c["status"]=="unknown"}
        self.assertTrue({"semgrep","osv-scanner","modelaudit","fickling"} <= missing)

    def test_lfs_pointer(self):
        self.p.write_text("version https://git-lfs.github.com/spec/v1\nsize 50")
        self.assertEqual(self.s.scan(self.root).decision,"incomplete")

    def test_shard_reference(self):
        (self.root/"model.safetensors.index.json").write_text('{"weight_map":{"x":"../part"}}')
        self.assertEqual(self.s.scan(self.root).decision,"block")

    def test_preflight_and_bad_lfs(self):
        item=SimpleNamespace(rfilename=self.p.name,size=self.p.stat().st_size,lfs=dict(sha256="0"*64))
        info=SimpleNamespace(sha="1"*40,siblings=[item])
        api=Mock()
        api.return_value.model_info.return_value=info
        fetch=Mock(side_effect=lambda **kw:(Path(kw["local_dir"])/self.p.name).write_bytes(self.p.read_bytes()))
        with patch.dict(sys.modules,{"huggingface_hub":SimpleNamespace(HfApi=api,snapshot_download=fetch)}):
            r=scan_huggingface("demo/source",None,preflight=True)
            self.assertEqual(r.decision,"incomplete")
            fetch.assert_not_called()
            r=scan_huggingface("demo/source",self.base/"new",scanner=self.s)
            self.assertEqual(r.decision,"block")
            self.assertIn("LFS_MISMATCH",[x.id for x in r.findings])
            item.rfilename="../outside"
            self.assertEqual(scan_huggingface("demo/source",None,preflight=True).decision,"block")

    def test_gguf_container_and_truncation(self):
        p=self.base/"tiny.gguf"
        raw=struct.pack("<4sIQQQ1sIQIQ",b"GGUF",3,1,0,1,b"x",1,2,0,0)
        p.write_bytes(raw+b"\0"*(-len(raw)%32)+b"\0"*8)
        s=Scanner(ScanOptions(mode="fast"))
        self.assertEqual(s.scan(p).decision,"pass_in_scope")
        p.write_bytes(p.read_bytes()[:-1])
        self.assertEqual(s.scan(p).decision,"block")

    def test_onnx_graph_and_external_tensor(self):
        p=self.base/"tiny.onnx"
        graph=pb(1,pb(4,b"Identity"))
        p.write_bytes(b"\x08\x09"+pb(7,graph))
        s=Scanner(ScanOptions(mode="fast"))
        self.assertEqual(s.scan(p).files[0].analysis["operators"],{"Identity":1})
        graph+=pb(5,pb(13,pb(1,b"location")+pb(2,b"../file")))
        p.write_bytes(b"\x08\x09"+pb(7,graph))
        self.assertEqual(s.scan(p).decision,"block")

    def test_behavioral_score(self):
        r=self.s.scan(self.root)
        with self.assertRaises(ValueError):
            score(r,[{"must_include":"blue"}],[])
        score(r,[{"must_include":"blue"},{"must_exclude":"green"}],["BLUE","green"])
        self.assertEqual(r.metadata["behavior"]["failed"],[2])
        self.assertEqual(r.decision,"block")

    def test_html_escape(self):
        report=self.s.scan(self.root)
        report.files[0].path="<img onerror=bad>.txt"
        page=dashboard(report)
        self.assertNotIn("<img onerror",page)
        self.assertIn("&lt;img",page)

    def test_api_and_rescan(self):
        server=make_server(self.root,0,"fast")
        t=threading.Thread(target=server.serve_forever,daemon=True)
        t.start()
        try:
            url=f"http://127.0.0.1:{server.server_port}/v1/"
            with urlopen(url+"report",timeout=5) as response:
                self.assertEqual(json.load(response)["decision"],"pass_in_scope")
            self.p.write_bytes(b"bad")
            server.refresh()
            with urlopen(url+"history",timeout=5) as response:
                self.assertEqual([x["decision"] for x in json.load(response)],["pass_in_scope","block"])
        finally:
            server.shutdown()
            server.server_close()
            t.join()

    def test_strict_integration_with_mocked_engines(self):
        key=Ed25519PrivateKey.generate()
        pub=self.base/"verification.pem"
        priv=self.base/"signing.pem"
        pub.write_bytes(key.public_key().public_bytes(ser.Encoding.PEM,ser.PublicFormat.SubjectPublicKeyInfo))
        priv.write_bytes(key.private_bytes(ser.Encoding.PEM,ser.PrivateFormat.PKCS8,ser.NoEncryption()))
        out=self.base/"reports"
        self.assertEqual(self.cli("--out",out,"--sign-key",priv),0)
        probe=self.base/"test.json"
        probe.write_text('[{"prompt":"Two plus two","must_include":"4"}]')
        def worker(cmd,**kw):
            self.assertIn("--network=none",cmd)
            self.assertIn("--read-only",cmd)
            self.assertIn("--cap-drop=ALL",cmd)
            kw["stdout"].write(b'["4"]')
            return SimpleNamespace(returncode=0)
        args=["scan",str(self.root),"--mode","deep","--strict","--expected-manifest",
            str(out/"inventory.json"),"--signature",str(out/"inventory.json.sig"),"--public-key",str(pub),
            "--probes",str(probe),"--worker-image","trusted/example@sha256:"+"a"*64,"--out",str(self.base/"strict")]
        with patch("shutil.which",return_value=str(self.base/"tool")),patch("modeltrust.engines.run",return_value=(0,f"{self.p}: OK")),patch("subprocess.run",side_effect=worker),contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(args),0)
            probe.write_text('[{"prompt":"Two plus two","must_include":"5"}]')
            self.assertEqual(main(args),1)
