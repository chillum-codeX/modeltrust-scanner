"""Build small deterministic numerical fixtures, then scan them. No downloads."""
import json
from pathlib import Path
import struct
import numpy as np
from modeltrust.cli import main


def save(path, tensors):
    data=bytearray()
    header={}
    for name,a in tensors.items():
        start=len(data)
        data.extend(a.astype("<f4").tobytes())
        header[name]=dict(dtype="F32",shape=list(a.shape),data_offsets=[start,len(data)])
    buf=json.dumps(header,separators=(",",":")).encode()
    buf+=b" "*(-len(buf)%8)
    path.write_bytes(struct.pack("<Q",len(buf))+buf+data)


def example(root):
    rng=np.random.default_rng(72)
    for which in ("baseline","candidate"):
        folder=root/which
        folder.mkdir(parents=True,exist_ok=True)
        tensors={}
        for i in range(3):
            for proj in ("q_proj","v_proj"):
                prefix=f"model.layers.{i}.self_attn.{proj}.lora_"
                for k,shape in [("A",(8,128)),("B",(128,8))]:
                    key=prefix+k+".weight"
                    if which=="baseline":
                        tensors[key]=rng.normal(0,.02,shape)
                    else:
                        tensors[key]=original[key].copy()
        if which=="baseline":
            original=tensors
        else:
            tensors["model.layers.1.self_attn.q_proj.lora_B.weight"][:,1:]=0.
            tensors["model.layers.2.self_attn.v_proj.lora_A.weight"][0,0]=np.nan
        save(folder/"adapter_model.safetensors",tensors)
        (folder/"adapter_config.json").write_text(json.dumps(dict(peft_type="LORA",r=8,
            base_model_name_or_path="synthetic/fixture",lora_alpha=16)))


if __name__=="__main__":
    root=Path("demo")
    example(root)
    rc=main(["scan",str(root/"candidate"),"--reference",str(root/"baseline"),
             "--mode","deep","--no-antivirus","--no-modelscan","--out",str(root/"results")])
    if rc!=3:
        raise SystemExit("Expected incomplete coverage for a deliberately non-finite pair")
    print("Expected findings and coverage gap. Open demo/results/report.html")
