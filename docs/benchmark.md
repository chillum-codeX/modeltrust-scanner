# Detection benchmark

This page compares ModelTrust's built-in static checks with four open-source model scanners on a labelled corpus of 160 artifacts: 50 malicious and 110 benign. Every tool scanned one sample at a time as a separate process. No sample was loaded by the harness.

## Results

Measured on 19 December 2026 on Linux. ModelTrust ran in `fast` mode, without ClamAV or ModelScan. ModelScan 0.8.8 ran under Python 3.12 because it does not install on 3.13; the other tools ran under Python 3.13.

| Tool | Malicious blocked | Benign blocked | Malicious blocked or alerted | Benign blocked or alerted | Errors | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ModelTrust (this change) | 50/50 | 0/110 | 50/50 | 14/110 | 0 | 22.2 |
| picklescan 1.0.5 | 35/50 | 0/110 | 35/50 | 0/110 | 5 | 19.6 |
| ModelScan 0.8.8 | 25/50 | 0/110 | 25/50 | 0/110 | 113 | 51.1 |
| fickling 0.1.13 | 38/50 | 101/110 | 38/50 | 101/110 | 19 | 17.0 |
| ModelAudit 0.3.3 | 44/50 | 0/110 | 46/50 | 13/110 | 4 | 287.9 |

**Blocked** is a tool's strongest verdict: ModelTrust exit 1, a ModelAudit issue of critical severity, or exit 1 from picklescan, ModelScan and fickling, which have a single alert level. **Alerted** adds weaker verdicts that still stop a pipeline: ModelTrust `review` or `incomplete`, and ModelAudit warnings. An **error** is any other non-zero exit and never counts as a detection. **Seconds** is the summed run time of every process, with six samples in parallel, including interpreter start-up.

### By format

Each cell shows malicious samples blocked · benign samples blocked.

| Format | Malicious / benign | ModelTrust | picklescan | ModelScan | fickling | ModelAudit |
| --- | --- | --- | --- | --- | --- | --- |
| pickle | 30 / 10 | 30/30 · 0/10 | 26/30 · 0/10 | 20/30 · 0/10 | 30/30 · 8/10 | 30/30 · 0/10 |
| torch | 7 / 2 | 7/7 · 0/2 | 7/7 · 0/2 | 4/7 · 0/2 | 0/7 · 0/2 | 5/7 · 0/2 |
| numpy | 2 / 2 | 2/2 · 0/2 | 2/2 · 0/2 | 0/2 · 0/2 | 1/2 · 1/2 | 2/2 · 0/2 |
| keras | 4 / 2 | 4/4 · 0/2 | 0/4 · 0/2 | 1/4 · 0/2 | 1/4 · 1/2 | 4/4 · 0/2 |
| template | 4 / 3 | 4/4 · 0/3 | 0/4 · 0/3 | 0/4 · 0/3 | 4/4 · 3/3 | 0/4 · 0/3 |
| joblib | 3 / 3 | 3/3 · 0/3 | 0/3 · 0/3 | 0/3 · 0/3 | 2/3 · 1/3 | 3/3 · 0/3 |
| safetensors | 0 / 1 | – · 0/1 | – · 0/1 | – · 0/1 | – · 0/1 | – · 0/1 |
| real template | 0 / 87 | – · 0/87 | – · 0/87 | – · 0/87 | – · 87/87 | – · 0/87 |

picklescan and fickling are pickle scanners and ModelScan does not support several of these formats. Their results outside pickles reflect scope rather than quality. Within pickles, fickling blocked every attack but also blocked 8 of 10 benign pickles.

### What separates the tools

- **Broken and truncated pickles.** A loader runs every instruction before the broken one. picklescan and ModelScan stop with an error.
- **ZIP metadata tricks.** A plaintext `data.pkl` marked encrypted, and local and central file names that differ, made ModelAudit, ModelScan and fickling exit with an error. picklescan and ModelTrust blocked both; ModelTrust reads members through their local headers as PyTorch's reader does and names the anomaly.
- **joblib.** Payloads after inline array bytes, inside zlib compression, or in alignment padding that plain `pickle.load` executes. ModelAudit blocked all three. ModelTrust also parses benign joblib files, compressed or not, without errors.
- **Chat templates.** ModelAudit warned on two direct Jinja sandbox escapes and missed two whose dunder names are assembled from string pieces. ModelTrust folds constant string expressions before matching.
- **Real-world templates.** ModelTrust analysed all 87 llama.cpp templates and raised nothing. ModelAudit warned on one and exited with an error on two. picklescan does not read templates, fickling blocked every snapshot, and ModelScan does not support the format.

### Where ModelTrust is weaker

- At the alerted threshold ModelTrust raises 14 benign alerts and ModelAudit 13. Any pickle with imports gets a `review` decision, because an allowlist cannot prove a third-party class harmless.
- HDF5 files are scanned as bytes for Keras configurations; the HDF5 structure is not parsed, so those scans report `incomplete`.
- TorchScript code inside archives is flagged for review, not analysed.

## Limits of this corpus

The corpus was written by ModelTrust contributors in the same change that added these detections. Many malicious samples exercise exactly the techniques ModelTrust now handles, so the corpus favours ModelTrust. It shows coverage of known techniques, not performance on attacks nobody has catalogued. Independent corpora and real malicious uploads are needed for that.

The benign PyTorch samples are hand-assembled in the layout `torch.save` writes, because PyTorch was not installed. The scikit-learn and joblib samples were produced by those libraries. The 87 real-world chat templates come from the `models/templates` folder of [llama.cpp](https://github.com/ggml-org/llama.cpp). Each one was wrapped in a minimal snapshot with one Safetensors file.

## Reproduce

```sh
python -m pip install ".[all]" h5py scikit-learn joblib
git clone --depth 1 --filter=blob:none --sparse https://github.com/ggml-org/llama.cpp
git -C llama.cpp sparse-checkout set models/templates
python benchmarks/corpus.py corpus --templates llama.cpp/models/templates
python benchmarks/compare.py corpus --json results.json
```

`compare.py` uses whichever of picklescan, modelscan, fickling and modelaudit are on `PATH`, or the tools given with `--tool NAME="COMMAND {path}"`. Run it in a disposable environment. The corpus contains working payloads that only echo a string, and no file in it should ever be loaded.

## Every sample

The 87 real-world templates are omitted below. None was blocked by any tool except fickling.

| Sample | Label | ModelTrust | picklescan | ModelScan | fickling | ModelAudit |
| --- | --- | --- | --- | --- | --- | --- |
| os.system, protocol 0 text opcodes | malicious | block | block | block | block | block |
| os.system, protocol 2 | malicious | block | block | block | block | block |
| posix.system through STACK_GLOBAL | malicious | block | block | block | block | block |
| builtins.exec | malicious | block | block | block | block | block |
| builtins.eval | malicious | block | block | block | block | block |
| subprocess.Popen | malicious | block | block | block | block | block |
| getattr(__import__('os'), 'system') | malicious | block | block | block | block | block |
| importlib.import_module and getattr | malicious | block | block | block | block | block |
| runpy._run_code | malicious | block | block | block | block | block |
| pty.spawn | malicious | block | block | block | block | block |
| webbrowser.open exfiltration | malicious | block | block | block | block | block |
| timeit.timeit code string | malicious | block | block | – | block | block |
| cProfile.run code string | malicious | block | block | – | block | block |
| pdb.run code string | malicious | block | block | block | block | block |
| numpy.testing runstring gadget | malicious | block | block | – | block | block |
| pydoc.locate('os.system') indirect call | malicious | block | block | – | block | block |
| operator.methodcaller gadget | malicious | block | block | block | block | block |
| asyncio subprocess transport gadget | malicious | block | block | – | block | block |
| _posixsubprocess.fork_exec | malicious | block | – | – | block | block |
| _pickle.loads of an embedded payload | malicious | block | block | block | block | block |
| benign pickle followed by a malicious one | malicious | block | block | block | block | block |
| payload then invalid opcode (broken pickle) | malicious | block | error | error | block | block |
| payload then truncated string | malicious | block | error | error | block | block |
| STACK_GLOBAL operands fetched from memo | malicious | block | block | block | block | block |
| __builtin__.eval (Python 2 module name) | malicious | block | block | block | block | block |
| pickle with an unregistered extension | malicious | block | block | block | block | block |
| joblib extension | malicious | block | block | block | block | block |
| payload in the fourth stream of a legacy torch file | malicious | block | block | – | block | block |
| dotted qualified name reaching builtins | malicious | block | – | – | block | block |
| builtins.breakpoint | malicious | block | block | block | block | block |
| malicious data.pkl | malicious | block | block | block | error | block |
| malicious data.pkl with .bin suffix | malicious | block | block | block | error | block |
| malicious archive with nonstandard suffix | malicious | block | block | block | error | block |
| encryption flag set on plaintext data.pkl | malicious | block | block | error | error | error |
| local and central file names differ | malicious | block | block | error | error | error |
| payload in TorchScript constants.pkl | malicious | block | block | block | error | block |
| data.pkl calls torch.load on embedded bytes | malicious | block | block | – | error | block |
| object array carrying a pickle | malicious | block | block | error | block | block |
| object array inside NPZ | malicious | block | block | error | error | block |
| Keras 3 Lambda layer | malicious | block | – | error | error | block |
| Keras 3 config imports os.system | malicious | block | – | error | error | block |
| Keras 3 config disables safe mode | malicious | block | – | error | error | block |
| legacy HDF5 Lambda layer | malicious | block | – | block | block | block |
| GGUF chat template with Jinja sandbox escape | malicious | block | – | error | block | alert |
| tokenizer_config.json template with attr and escapes | malicious | block | – | error | block | alert |
| dunder names assembled from string pieces | malicious | block | – | error | block | – |
| dunder names hidden with the reverse filter | malicious | block | – | error | block | – |
| scikit-learn forest, joblib.dump | benign | alert | error | error | block | alert |
| scikit-learn pipeline, zlib-compressed joblib | benign | alert | – | error | error | alert |
| scikit-learn forest, xz-compressed joblib | benign | alert | – | error | error | alert |
| scikit-learn pipeline, pickle protocol 5 | benign | alert | – | – | block | alert |
| payload placed after inline joblib array bytes | malicious | block | error | error | block | block |
| zlib-compressed joblib payload | malicious | block | – | error | error | block |
| payload in joblib padding that plain pickle executes | malicious | block | error | error | block | block |
| plain dictionary | benign | – | – | – | – | – |
| protocol 0 list | benign | – | – | – | block | – |
| set and bytes (builtins.set, _codecs.encode) | benign | alert | – | – | block | alert |
| torch-style state dict | benign | alert | – | – | block | alert |
| estimator class outside the allowlist | benign | alert | – | – | block | alert |
| legacy torch serialization with raw storages | benign | alert | – | – | block | alert |
| torch.save archive | benign | alert | – | – | error | alert |
| torch.save archive with .bin suffix | benign | alert | – | – | error | alert |
| numpy array pickle, protocol 2 | benign | alert | – | – | block | alert |
| numpy array pickle, protocol 5 | benign | alert | – | – | block | alert |
| float32 array | benign | – | – | error | block | – |
| two arrays | benign | – | – | error | error | – |
| Keras 3 Dense model | benign | – | – | error | error | – |
| legacy HDF5 Dense model | benign | alert | – | – | block | – |
| GGUF with an ordinary chat template | benign | – | – | error | block | – |
| tokenizer_config.json using namespace() | benign | – | – | error | block | – |
| tokenizer_config.json with a Llama-style template | benign | – | – | error | block | – |
| float32 tensor | benign | – | – | error | error | – |
| OrderedDict, protocol 4 | benign | alert | – | – | – | – |
