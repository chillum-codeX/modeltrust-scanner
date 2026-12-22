"""Bounded GGUF directory and ONNX protobuf graph inspection. No runtime loaders."""
import hashlib
import struct
from collections import Counter
from .report import Finding, Check


class Limit(Exception):
    pass


def gguf(f, rec, issues, cap):
    def read(n):
        if n>cap-f.tell():
            raise Limit("GGUF metadata budget exceeded")
        data = f.read(n)
        if len(data)!=n:
            raise ValueError("Truncated GGUF")
        return data

    def number(size=4):
        return int.from_bytes(read(size),"little")

    def string():
        return read(number(8)).decode("utf-8")

    budget = 1000000
    def value(t,level=0):
        nonlocal budget
        budget -= 1
        if budget<0 or level>6:
            raise Limit("Metadata array budget")
        if t==8:
            return string()
        if t==9:
            typ,n = number(),number(8)
            if n>budget:
                raise Limit("Array budget")
            for _ in range(n):
                value(typ,level+1)
            return None
        if t>12:
            raise Limit("Unknown metadata type")
        fmt = "BbHhIif?xxQqd"[t]
        return struct.unpack("<"+fmt,read(struct.calcsize("<"+fmt)))[0]

    if read(4)!=b"GGUF":
        raise ValueError("Bad GGUF magic")
    version = number()
    if version not in (2,3):
        raise Limit("Only little-endian GGUF v2/v3 supported")
    count,meta = number(8),number(8)
    if count>150000 or meta>50000:
        raise Limit("GGUF directory limit")
    keys=set()
    alignment=32
    for _ in range(meta):
        key=string()
        if key in keys:
            raise ValueError("Repeated metadata key")
        keys.add(key)
        t=number()
        v=value(t)
        if key=="general.alignment":
            if t!=4 or not 8<=v<=65536 or v&(v-1):
                raise ValueError("Invalid alignment")
            alignment=v
        if key=="general.architecture" and isinstance(v,str):
            rec.analysis["architecture"]=v[:128]
        if key.startswith("tokenizer.chat_template"):
            if isinstance(v, str):
                rec.analysis.setdefault("chat_template_digests", {})[key] = hashlib.sha256(v.encode()).hexdigest()
            issues.append(Finding("CHAT_TEMPLATE","medium",rec.path,"Review embedded GGUF chat template"))
    # GGML type -> block elements, bytes
    sizes={0:(1,4),1:(1,2),2:(32,18),3:(32,20),6:(32,22),7:(32,24),8:(32,34),
           10:(256,84),11:(256,110),12:(256,144),13:(256,176),14:(256,210),
           24:(1,1),25:(1,2),26:(1,4),27:(1,8),28:(1,8),30:(1,2)}
    spans=[]
    seen=set()
    unknown=0
    types=Counter()
    for _ in range(count):
        name=string()
        if not name or name in seen or len(name.encode())>64:
            raise ValueError("Bad or repeated tensor name")
        seen.add(name)
        dim=number()
        if not 1<=dim<=4:
            raise ValueError("Bad tensor rank")
        shape=[number(8) for _ in range(dim)]
        t,off=number(),number(8)
        types[str(t)]+=1
        if min(shape)==0 or off%alignment:
            raise ValueError("Bad tensor dimensions or offset")
        if t in sizes:
            block,size=sizes[t]
            if shape[0]%block:
                raise ValueError("Misaligned quantization block")
            for n in shape:
                size*=n
            size//=block
        else:
            unknown+=1
            size=1
        spans.append((off,off+size))
    start=(f.tell()+alignment-1)//alignment*alignment
    last=0
    for left,right in sorted(spans):
        if left<last or start+right>rec.size:
            raise ValueError("Overlapping or out-of-range GGUF tensors")
        if not unknown and left!=(last+alignment-1)//alignment*alignment:
            raise ValueError("Unexpected gap in GGUF data")
        last=right
    if not count:
        raise Limit("No tensor data in GGUF")
    if not unknown and rec.size-start-last>=alignment:
        raise ValueError("Unclaimed GGUF payload")
    rec.analysis.update(version=version,tensors_count=count,types=dict(types),metadata_count=meta)
    rec.checks.append(Check("gguf_directory","unknown" if unknown else "pass",
                            f"{count} tensors, {unknown} unsupported layouts. Directory checks only"))


def onnx(f,rec,issues,cap):
    if rec.size>cap:
        raise Limit("ONNX graph exceeds protobuf inspection budget")
    data=memoryview(f.read(cap))
    budget=300000
    def fields(buf):
        nonlocal budget
        i=0
        def varint():
            nonlocal i
            x=0
            for shift in range(0,70,7):
                if i>=len(buf):
                    raise ValueError("Truncated varint")
                v=buf[i]
                i+=1
                x|=(v&127)<<shift
                if v<128:
                    return x
            raise ValueError("Invalid protobuf varint")
        while i<len(buf):
            budget-=1
            if budget<0:
                raise Limit("ONNX field limit")
            tag=varint()
            k,w=tag>>3,tag&7
            if not k or w not in (0,1,2,5):
                raise ValueError("Invalid protobuf key")
            if w==0:
                yield k,varint()
            else:
                n=varint() if w==2 else (8 if w==1 else 4)
                if n>len(buf)-i:
                    raise ValueError("Truncated protobuf field")
                yield k,buf[i:i+n]
                i+=n

    def label(v):
        if isinstance(v,int) or len(v)>4096:
            raise ValueError("Invalid protobuf name")
        return bytes(v).decode("utf8")

    ops=Counter()
    partial=set()
    def tensor(buf):
        for k,v in fields(buf):
            if k==13 or (k==14 and v==1):
                partial.add("external tensor")
                if k==13:
                    entry={a:label(b) for a,b in fields(v) if a in (1,2)}
                    if entry.get(1)=="location":
                        path=entry.get(2,"")
                        if not path or ":" in path or "\\" in path or any(p in ("",".","..") for p in path.split("/")):
                            issues.append(Finding("ONNX_EXTERNAL_PATH","high",rec.path,"External tensor path is unsafe"))
    def graph(buf,depth=0):
        if depth>8:
            raise Limit("ONNX recursion limit")
        for k,v in fields(buf):
            if k==5:
                tensor(v)
            if k==15:
                partial.add("sparse initializer")
            if k!=1:
                continue
            op=domain=""
            for a,b in fields(v):
                if a==4:
                    op=label(b)
                if a==7:
                    domain=label(b)
                if a==5:
                    for n,att in fields(b):
                        if n in (5,10):
                            tensor(att)
                        if n in (6,11):
                            graph(att,depth+1)
                        if n in (22,23):
                            partial.add("sparse attribute")
            if not op:
                raise ValueError("Missing ONNX operator")
            ops[(domain+"::" if domain else "")+op]+=1
            if domain not in ("","ai.onnx","ai.onnx.ml"):
                issues.append(Finding("CUSTOM_ONNX_OP","medium",rec.path,"Review custom ONNX operator",domain[:100]+" "+op[:100]))
    graphs=ir=0
    for k,v in fields(data):
        if k==1:
            ir=v
        if k==7:
            graph(v)
            graphs+=1
        if k in (20,25):
            partial.add("training graph or local function")
    if graphs!=1 or type(ir)!=int or not ir:
        raise ValueError("Invalid ONNX model envelope")
    if not ops:
        partial.add("no operators")
    rec.analysis.update(operators=dict(ops),ir_version=ir)
    rec.checks.append(Check("onnx_graph","unknown" if partial else "pass",
                         f"{sum(ops.values())} operators. "+(", ".join(sorted(partial)) or "Wire and operator checks only")))
