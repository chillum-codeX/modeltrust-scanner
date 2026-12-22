"""Inspect a read-only local snapshot. No deserialization of model objects."""
import hashlib
import json
import os
import stat
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass,replace
from pathlib import Path,PurePosixPath

from . import formats,containers,weights
from .engines import external
from .policy import POLICIES, apply_safetensors_policy
from .integrity import digest,unique
from .report import Report,Check,FileRecord,Finding,VERSION


@dataclass(frozen=True)
class ScanOptions:
    max_files:int=20000
    max_file_bytes:int=128*1024**3
    max_parse_bytes:int=16*1024**2
    max_header_bytes:int=16*1024**2
    max_archive_members:int=10000
    modelscan:bool=True
    antivirus:bool=True
    tool_timeout:int=120
    mode:str="standard"
    jobs:int=2
    strict:bool=False
    fickling:bool=False
    modelaudit:bool=False
    osv:bool=False
    semgrep_rules:str|None=None
    picklescan:bool=False
    yara_rules:str|None=None
    cache:str|None=None
    lora_family:str|None=None
    policy:str="default"

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError("Unknown intake policy")
        if self.lora_family is not None:
            from .family import BASES
            if self.mode!="deep" or self.lora_family not in BASES:
                raise ValueError("A supported LoRA family requires deep mode")
        if self.mode not in ("fast","standard","deep") or not 1<=self.jobs<=16:
            raise ValueError("Choose fast, standard or deep and 1–16 workers")
        if min(self.max_files,self.max_file_bytes,self.max_parse_bytes,self.max_header_bytes,
               self.max_archive_members,self.tool_timeout)<=0:
            raise ValueError("Limits must be positive")


def stamp(s):
    # On Windows lstat and fstat can disagree about the meaning of ctime.
    # Compare creation times across APIs and change times within each API.
    created = getattr(s,"st_birthtime_ns",None) if os.name=="nt" else s.st_ctime_ns
    return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,created


def observation(s):
    return stamp(s),s.st_ctime_ns


def file_digest(f, size):
    """Hash exactly the bytes inventoried at open, with one bounded reusable buffer."""
    h = hashlib.sha256()
    buf = memoryview(bytearray(min(size, 1024**2)))
    while size:
        n = f.readinto(buf[:size])
        if not n:
            raise OSError("Truncated input")
        h.update(buf[:n])
        size -= n
    return h.hexdigest()


def custom_loader(obj):
    """Walk parsed config without resolving any repository references."""
    if isinstance(obj, dict):
        if obj.get("auto_map") or obj.get("trust_remote_code"):
            return True
        return any(custom_loader(value) for value in obj.values() if isinstance(value, (dict, list)))
    if isinstance(obj, list):
        return any(custom_loader(value) for value in obj if isinstance(value, (dict, list)))
    return False


def text_check(f,r,limit,issues):
    if r.size>limit:
        r.checks.append(Check("text","unknown","Text analysis budget exceeded"))
        return
    raw=f.read(r.size)
    if len(raw) != r.size:
        raise OSError("Truncated text input")
    s=raw.decode("utf8")
    name=PurePosixPath(r.path).name.lower()
    if name.endswith(".json"):
        d=json.loads(s,object_pairs_hook=unique)
        if custom_loader(d):
            issues.append(Finding("REMOTE_CODE","medium",r.path,"Review custom model or tokenizer implementation"))
        if isinstance(d,dict):
            if "chat_template" in d:
                template = d["chat_template"]
                content = template if isinstance(template, str) else json.dumps(template, sort_keys=True)
                r.analysis["chat_template_sha256"]=hashlib.sha256(content.encode()).hexdigest()
                issues.append(Finding("CHAT_TEMPLATE","medium",r.path,"Inspect chat template before enabling tool calls"))
            for field in ("model_type","base_model_name_or_path","peft_type","architectures"):
                if field in d:
                    r.analysis[field]=str(d[field])[:200]
            if name.endswith(".safetensors.index.json") and "weight_map" not in d:
                raise ValueError("Safetensors index lacks weight_map")
            if name.endswith(".index.json") and "weight_map" in d:
                if not isinstance(d["weight_map"],dict) or not all(isinstance(x,str) for x in d["weight_map"].values()):
                    raise ValueError("Invalid shard map")
                shards=sorted(set(d["weight_map"].values()))
                if not shards:
                    raise ValueError("Empty shard map")
                r.analysis["shards"]=shards
        elif name.endswith(".safetensors.index.json"):
            raise ValueError("Safetensors index must be an object")
    if name.endswith((".jinja",".jinja2")):
        r.analysis["chat_template_sha256"]=hashlib.sha256(raw).hexdigest()
        issues.append(Finding("CHAT_TEMPLATE","medium",r.path,"Review template code"))
    if formats.dependency_file(name):
        r.analysis["dependency_lines"]=len([x for x in s.splitlines() if x.strip() and not x.startswith("#")])
        issues.append(Finding("DEPENDENCIES","medium",r.path,"Review and audit declared dependencies separately"))
    r.checks.append(Check("text","pass","Encoding and selected configuration checks only"))


class Scanner:
    def __init__(self,options=None):
        self.options=options or ScanOptions()

    def scan(self,target,revision=None,*,reference=None):
        start=time.perf_counter()
        root=Path(target).absolute()
        o=self.options
        rep=Report(str(target),revision)
        rep.metadata.update(mode=o.mode,strict=o.strict,workers=o.jobs,policy=o.policy)
        rep.checks.append(Check("behavioral_backdoor","unknown","No behavior probes run. Hidden triggers remain possible.",o.strict))
        rep.checks.append(Check("publisher","unknown","No publisher key verified",
                                o.strict or o.policy=="safetensors-only"))
        if o.strict and o.mode!="deep":
            rep.checks.append(Check("deep_mode","unknown","Strict policy requires deep mode"))
        if o.strict and o.cache:
            raise ValueError("Strict runs recompute numerical checks. Omit --cache")
        for rules in (o.semgrep_rules,o.yara_rules):
            if rules and (not Path(rules).is_file() or Path(rules).resolve().is_relative_to(root.resolve())):
                raise ValueError("Use trusted rule files outside the scanned input")
        if o.cache and (Path(o.cache).resolve().is_relative_to(root.resolve()) or root.resolve().is_relative_to(Path(o.cache).resolve())):
            raise ValueError("Use a private cache directory separate from the input")
        if root.is_symlink():
            rep.findings.append(Finding("SYMLINK","high",root.name,"Root link rejected"))
            return rep
        if not root.is_file() and not root.is_dir():
            rep.checks.append(Check("target","invalid","No regular file or directory at target"))
            return rep
        paths=self._walk(root,rep)
        if not paths:
            rep.checks.append(Check("target","invalid","No files to examine"))
            return rep
        snapshots={}
        with ThreadPoolExecutor(max_workers=o.jobs) as pool:
            for (path,name),(rec,issues,identity) in zip(paths,pool.map(self._file,paths)):
                rep.files.append(rec)
                rep.findings.extend(issues)
                if identity:
                    snapshots[path]=identity
        by_path={f.path:f for f in rep.files}
        for rec in rep.files:
            for shard in rec.analysis.get("shards",[]):
                if not shard or ":" in shard or "\\" in shard or any(x in ("",".","..") for x in shard.split("/")):
                    rep.findings.append(Finding("SHARD_PATH","high",rec.path,"Unsafe shard reference"))
                elif str(PurePosixPath(rec.path).parent/shard) not in by_path:
                    rep.findings.append(Finding("MISSING_SHARD","high",rec.path,"Missing shard",shard[:180]))
                elif rec.path.lower().endswith(".safetensors.index.json"):
                    target = by_path[str(PurePosixPath(rec.path).parent / shard)]
                    if target.kind != "safetensors" or not shard.lower().endswith(".safetensors"):
                        rep.findings.append(Finding("SHARD_FORMAT", "high", rec.path,
                                                    "Safetensors index points to a different format", shard[:180]))
        if o.mode=="deep" and any(x.kind in {"gguf","onnx"} for x in rep.files):
            rep.checks.append(Check("numeric_coverage","unknown","GGUF and ONNX numerical analysis unavailable"))
        if any(x.analysis.get("peft_type","").upper()=="LORA" for x in rep.files) and not any(
                "lora" in x.analysis for x in rep.files):
            rep.checks.append(Check("lora_coverage","unknown","Declared LoRA adapter lacks measurable pairs",o.mode=="deep" or o.strict))
        if not any(x.kind in {"safetensors","gguf","onnx","pickle","numpy","zip","unknown","unclassified"} for x in rep.files):
            rep.checks.append(Check("weights","unknown","No supported model data found"))
        if o.mode=="deep" and not any(x.kind=="safetensors" for x in rep.files):
            rep.checks.append(Check("numeric","unknown","Deep analysis requires Safetensors"))
        if o.mode=="fast" and not o.strict:
            rep.checks.append(Check("external","skipped","Fast mode uses built-in checks only",False))
        else:
            external(rep,root,o)
        if o.policy == "safetensors-only":
            apply_safetensors_policy(rep)
        if o.lora_family:
            from .family import assess
            assess(rep,o.lora_family)
        if reference:
            # The reference supplies comparison data. Intake checks apply to the candidate.
            base=Scanner(replace(o,policy="default",strict=False,antivirus=False,modelscan=False,
                                 picklescan=False,yara_rules=None,semgrep_rules=None,
                                 fickling=False,modelaudit=False,osv=False)).scan(reference)
            weights.compare(rep,base)
        for p,identity in snapshots.items():
            try:
                if observation(p.lstat())==identity:
                    continue
            except OSError:
                pass
            rep.checks.append(Check("stability","fail","File changed during analysis"))
        if root.is_dir():
            post=Report("post")
            after=self._walk(root,post)
            if after!=paths or post.findings or any(c.status!="pass" for c in post.checks):
                rep.checks.append(Check("snapshot_inventory","unknown","Directory changed or inventory incomplete"))
        if len(snapshots)==len(paths):
            rep.metadata["artifact_digest"]=digest(rep)
        rep.metadata["elapsed_seconds"]=round(time.perf_counter()-start,5)
        return rep

    def _walk(self,root,rep):
        paths=[]
        def error(_):
            rep.checks.append(Check("inventory","unknown","Directory unreadable"))
        if root.is_file():
            return [(root,root.name)]
        for here,dirs,files in os.walk(root,onerror=error,followlinks=False):
            dirs.sort()
            for d in dirs.copy():
                p=Path(here,d)
                if p.is_symlink():
                    dirs.remove(d)
                    rep.findings.append(Finding("SYMLINK","high",str(p.relative_to(root)),"Directory link rejected"))
            for fn in sorted(files):
                if len(paths)>=self.options.max_files:
                    rep.checks.append(Check("inventory","unknown","File count exceeds configured limit"))
                    return paths
                p=Path(here,fn)
                paths.append((p,p.relative_to(root).as_posix()))
        rep.checks.append(Check("inventory","pass",f"{len(paths)} file entries"))
        return paths

    def _file(self,pair):
        path,name=pair
        o=self.options
        r=FileRecord(name,0,"unclassified")
        issues=[]
        identity=None
        try:
            st=path.lstat()
            if not stat.S_ISREG(st.st_mode):
                issues.append(Finding("SYMLINK" if stat.S_ISLNK(st.st_mode) else "NON_REGULAR",
                                      "high",name,"Link or special file rejected"))
                return r,issues,None
            r.size=st.st_size
            if r.size>o.max_file_bytes:
                r.checks.append(Check("size_limit","unknown","File exceeds scan limit"))
                return r,issues,None
            flags=os.O_RDONLY|getattr(os,"O_NOFOLLOW",0)|getattr(os,"O_NONBLOCK",0)|getattr(os,"O_BINARY",0)
            with os.fdopen(os.open(path,flags),"rb") as f:
                opened=os.fstat(f.fileno())
                if stamp(opened)!=stamp(st):
                    r.checks.append(Check("stability","fail","File changed before open"))
                    return r,issues,None
                identity=observation(st)
                prefix=f.read(128)
                f.seek(0)
                r.kind=formats.kind_for(name,prefix)
                if name.lower().endswith(".safetensors") and r.kind!="safetensors":
                    issues.append(Finding("FORMAT_MISMATCH","high",name,"File header conflicts with Safetensors suffix"))
                if prefix.startswith(b"version https://git-lfs.github.com/spec"):
                    r.kind="lfs_pointer"
                r.sha256=file_digest(f,r.size)
                r.checks.append(Check("sha256","pass","Full file hashed"))
                f.seek(0)
                try:
                    self._inspect(f,r,issues)
                finally:
                    if observation(os.fstat(f.fileno()))!=observation(opened):
                        r.checks.append(Check("stability","fail","Open file changed during inspection"))
        except containers.Limit as exc:
            r.checks.append(Check("parser_budget","unknown",str(exc)))
        except OSError:
            r.checks.append(Check("read","unknown","Read or I/O error"))
        except (ValueError,UnicodeError,RecursionError,OverflowError,TypeError,IndexError,KeyError) as exc:
            r.checks.append(Check("structure","fail","Malformed input"))
            issues.append(Finding("INVALID_STRUCTURE","high",name,"Invalid "+r.kind+" structure",str(exc)[:160]))
        except Exception as exc:
            r.checks.append(Check("inspection","unknown","Parser error "+type(exc).__name__))
        return r,issues,identity

    def _inspect(self,f,r,issues):
        o=self.options
        limit=o.max_parse_bytes
        if r.kind=="safetensors":
            checks,found=formats.parse_safetensors(f,r.size,r.path,o.max_header_bytes)
            r.checks.extend(checks)
            issues.extend(found)
            if checks[0].status=="pass" and o.mode=="deep":
                self._numeric(f,r,issues)
            elif o.mode!="deep":
                r.checks.append(Check("numeric","skipped","Use deep mode for tensor values",o.strict))
        elif r.kind in ("gguf","onnx"):
            getattr(containers,r.kind)(f,r,issues,limit)
            r.checks.append(Check("numeric","skipped","Container inspection only",o.strict))
        elif r.kind=="text":
            text_check(f,r,limit,issues)
        elif r.kind=="executable":
            issues.append(Finding("EXECUTABLE_ARTIFACT","high",r.path,"Binary or installable artifact"))
        elif r.kind in ("zip","numpy","pickle","code"):
            args={"zip":(limit,o.max_archive_members),"pickle":(limit,r.size),"numpy":(r.size,limit),"code":(limit,r.size)}
            checks,found=getattr(formats,"inspect_"+r.kind)(f,r.path,*args[r.kind])
            r.checks.extend(checks)
            issues.extend(found)
        else:
            r.checks.append(Check("unsupported_format","unknown","Weights not downloaded" if r.kind=="lfs_pointer" else "No structural parser"))

    def _numeric(self,f,r,issues):
        cache=self.options.cache
        if cache:
            directory=Path(cache)
            directory.mkdir(exist_ok=True,parents=True,mode=0o700)
            p=directory/(VERSION+"-"+r.sha256+".json")
            if p.is_file() and p.stat().st_size<64*1024**2:
                try:
                    obj=json.loads(p.read_bytes())
                    if obj["digest"]==r.sha256 and obj["checks"]:
                        checks=[Check(**c) for c in obj["checks"]]
                        findings=[Finding(**dict(x,file=r.path)) for x in obj["findings"]]
                        r.analysis=obj["analysis"]
                        r.checks.extend(checks)
                        issues.extend(findings)
                        r.analysis["cache_hit"]=True
                        return
                except (ValueError,KeyError,TypeError,OSError):
                    pass
        first=len(r.checks)
        pos=len(issues)
        weights.inspect_weights(f,r,issues)
        if cache and all(c.status=="pass" for c in r.checks[first:]):
            with tempfile.NamedTemporaryFile(dir=directory,delete=False,mode="w") as out:
                json.dump(dict(digest=r.sha256,analysis=r.analysis,checks=[vars(c) for c in r.checks[first:]],
                               findings=[vars(x) for x in issues[pos:]]),out,allow_nan=False)
            os.replace(out.name,p)
