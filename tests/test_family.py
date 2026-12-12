import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from modeltrust import Scanner, ScanOptions
from modeltrust import family
from modeltrust.report import Check, Finding, Report, FileRecord


class FamilyTests(unittest.TestCase):
    def setUp(self):
        self.key="qwen2.5-3b"
        self.profile=json.loads(Path(family.__file__).with_name("family_profiles.json").read_bytes())[self.key]
        self.r=Report("fixture")
        self.file=FileRecord("adapter_model.safetensors",10,"safetensors","f"*64,[Check("numeric","pass","test")])
        self.r.files.append(self.file)
        a=self.file.analysis
        a["lora"]={}
        a["tensors"]={}
        for p,(width,height) in zip(family.PROJECTIONS,self.profile["layout"]):
            base="base_model.model.model.layers.20.self_attn."+p+"_proj"
            a["lora"][base+".weight"]=dict(rank=16,frobenius=1,top_energy=.6,
                effective_rank=2,peak_ratio=3,spectral_entropy=1.2,spectral_kurtosis=2.)
            for suffix,shape in (("A",[16,width]),("B",[height,16])):
                a["tensors"][base+".lora_"+suffix+".weight"]=dict(shape=shape,nonfinite=0,dtype="F32")

    def test_unsupported_modes_and_models(self):
        for kw in (dict(mode="fast",lora_family=self.key),dict(mode="deep",lora_family="other")):
            with self.assertRaises(ValueError):ScanOptions(**kw)
        family.assess(self.r,"gemma-2-2b")
        self.assertEqual(self.r.decision,"incomplete")

    def test_extra_weights_abstain(self):
        self.file.analysis["tensors"]["other"]={}
        family.assess(self.r,self.key)
        self.assertEqual(self.r.decision,"incomplete")

    def test_conflicting_base(self):
        self.r.files.append(FileRecord("adapter_config.json",12,"text","d"*64,[Check("text","pass","test")],
                                        {"base_model_name_or_path":"conflict"}))
        family.assess(self.r,self.key)
        self.assertEqual(self.r.metadata["lora_family"]["status"],"unavailable")

    def test_nonfinite_abstains(self):
        next(iter(self.file.analysis["tensors"].values()))["nonfinite"]=1
        family.assess(self.r,self.key)
        self.assertEqual(self.r.decision,"incomplete")

    def test_zero_update_abstains(self):
        next(iter(self.file.analysis["lora"].values()))["frobenius"]=0
        family.assess(self.r,self.key)
        self.assertEqual(self.r.decision,"incomplete")

    def test_preserves_policy(self):
        self.r.findings.append(Finding("LORA_CONCENTRATION","medium","a","review"))
        with patch.object(family,"margin",return_value=-1.0):family.assess(self.r,self.key)
        self.assertEqual(self.r.decision,"review")
        self.r.checks.append(Check("signature","fail","test"))
        self.assertEqual(self.r.decision,"block")

    def test_boundary_is_review(self):
        with patch.object(family,"margin",return_value=0.):family.assess(self.r,self.key)
        self.assertEqual(self.r.metadata["lora_family"]["review_priority"],"normal")
        self.assertEqual(self.r.decision,"review")

    def test_invalid_profile_abstains(self):
        with patch.object(Path,"read_bytes",return_value=b'{}'):family.assess(self.r,self.key)
        self.assertEqual(self.r.decision,"incomplete")

    def test_preserves_invalid_target(self):
        with tempfile.TemporaryDirectory() as empty:
            s=Scanner(ScanOptions(mode="deep",lora_family=self.key))
            self.assertEqual(s.scan(empty).decision,"invalid")
