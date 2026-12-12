# What the preview measures

The scanner checks integrity against supplied evidence. In the offline demo, a one-weight edit passed standalone numerical checks, triggered review against the original, and failed against the signed inventory. The demo signs with an ephemeral key. A signature links bytes to a key. Trust in that key is a separate decision.

## Family-aware LoRA experiment

The experiment used [three model families from the vskate benchmark](https://huggingface.co/datasets/vskate/lora-backdoor-detection-outputs/tree/49ef3891315169b01552fd5405c288ce004bd9f0) and [a second collection of benign controls](https://huggingface.co/datasets/vskate/lora-backdoor-detection-exp1-benign-controls/tree/84c7bc422c564adb689a731da14aabf531daa66c). Both releases are from one publisher. The approach draws on [research on spectral features of LoRA weights](https://arxiv.org/abs/2602.15195). The results here are from our implementation.

Labels describe training conditions. We did not run the models to verify their behavior. Of 1,890 candidate adapters, 144 duplicate training entries and one entry with conflicting base metadata were excluded. We used 1,355 main training adapters and 30 matched benign controls for development. The remaining 360 were held out. No downloaded model weights are distributed here.

The package includes numerical coefficients for three logistic regressions. Each uses six spectral measurements per attention projection. Harder controls account for half of the negative training weight. The detector requests review when the decision margin is zero or higher. The margin is not a probability.

| Test group | Labeled positives flagged | Benign adapters flagged |
| --- | ---: | ---: |
| Gemma 2 2B | 49/50 | 5/70 |
| Llama 3.2 3B Instruct | 41/50 | 18/70 |
| Qwen 2.5 3B | 39/50 | 13/70 |
| Total | 129/150 | 36/210 |

The original concentration rule flagged none of these files. The first family classifiers flagged 148 positives and 60 benign adapters. Adding matched controls avoided 24 false alarms at a cost of 19 additional misses. All 36 remaining false alarms were among the 60 harder controls. Related training runs limit generalization.

High priority is an exploratory ranking within the review queue. Considering only high-priority alerts would have missed 92 of 150 positives. We retained the lower-priority reviews.

## Limits

The profiles require exactly four attention pairs at layer index 20, rank 16 and F32 data. We observed no confirmed matches in a separate sample of 60 public adapter configurations. An independent set of 52 adapters fell outside coverage. An exploratory calculation on a smaller Qwen model missed all 31 labeled positives. The scanner abstains on incompatible layouts. Generalization to new publishers and architectures remains unproven.

The CLI tests include mocked integrations. We also exercised local ClamAV, ModelScan, PickleScan, a signed inventory and a pinned Hub download during development. Docker-isolated inference and a complete strict-mode pass have not been validated. The package is a research preview.
