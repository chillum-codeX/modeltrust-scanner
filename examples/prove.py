"""Exercise the installed ModelTrust CLI with deterministic offline controls."""
import argparse
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

from cryptography.hazmat.primitives import serialization as ser
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from demo import example
from modeltrust import __version__


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    example(output)
    (output/"empty").mkdir()
    shutil.copytree(output/"baseline",output/"edited")
    path=output/"edited/adapter_model.safetensors"
    with path.open("r+b") as f:
        n=int.from_bytes(f.read(8),"little")
        header=json.loads(f.read(n))
        changed=next(k for k,t in header.items() if t["data_offsets"][0]==0)
        previous=struct.unpack("<f",f.read(4))[0]
        require(previous!=0,"Expected a nonzero first weight")
        f.seek(8+n)
        f.write(struct.pack("<f",0))

    results=[]
    def scan(label,source,expected,*extra):
        args=["scan",source,"--mode","deep","--no-antivirus","--no-modelscan",
              "--out",label,*map(str,extra)]
        proc=subprocess.run([sys.executable,"-m","modeltrust",*args],cwd=output,check=False)
        r=json.loads((output/label/"report.json").read_bytes())
        require(proc.returncode==expected==r["exit_code"] and r["version"]==__version__,label)
        ids=[f["id"] for f in r["findings"]]
        results.append(dict(case=label,source=source,exit=expected,decision=r["decision"],findings=ids))
        return r

    key=Ed25519PrivateKey.generate()
    (output/"demo-public.pem").write_bytes(key.public_key().public_bytes(
        ser.Encoding.PEM,ser.PublicFormat.SubjectPublicKeyInfo))
    with tempfile.TemporaryDirectory() as tmp:
        private=Path(tmp).resolve()/"signing.pem"
        private.write_bytes(key.private_bytes(ser.Encoding.PEM,ser.PrivateFormat.PKCS8,ser.NoEncryption()))
        scan("signed","baseline",0,"--sign-key",private)
    del key
    subprocess.run([sys.executable,"-m","modeltrust","verify","signed/report.json",
                    "signed/report.json.sig","demo-public.pem"],cwd=output,check=True)
    trust=["--expected-manifest","signed/inventory.json","--signature","signed/inventory.json.sig",
           "--public-key","demo-public.pem"]
    original=scan("verified","baseline",0,*trust)
    require(any(c["name"]=="publisher" and c["status"]=="pass" for c in original["checks"]),"signature")
    alone=scan("unreferenced","edited",0)
    ref=scan("compared","edited",4,"--reference","baseline")
    require(list(ref["metadata"]["reference"]["tensors_changed"])==[changed],"wrong tensor")
    blocked=scan("blocked","edited",1,*trust)
    require(any(x["id"]=="HASH_MISMATCH" for x in blocked["findings"]),"wrong block reason")
    require(len({r["metadata"]["artifact_digest"] for r in (alone,ref,blocked)})==1,"edited bytes differ")
    broken=scan("anomalies","candidate",3,"--reference","baseline","--pdf","anomalies/report.pdf")
    require({x["id"] for x in broken["findings"]}=={"NONFINITE","LORA_CONCENTRATION","REFERENCE_CHANGE"},
            "unexpected anomaly findings")
    require(len(broken["metadata"]["reference"]["tensors_changed"])==2,"expected two changed tensors")
    require(any(c["name"]=="lora_spectrum" and c["required"] and c["status"]=="unknown"
                for f in broken["files"] for c in f["checks"]),"expected unavailable pair")
    scan("invalid","empty",2)
    scan("strict","baseline",3,"--strict")
    summary=dict(version=__version__,tensor=changed,old_value=previous,new_value=0,
                 edited_digest=alone["metadata"]["artifact_digest"],cases=results)
    (output/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print(f"Verified {len(results)} outcomes and all five exit codes. See {output}/summary.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("proof-run"),help="Use a new directory")
    run(parser.parse_args().out.resolve())
