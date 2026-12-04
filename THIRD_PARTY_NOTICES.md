# Third-party sources and redistribution

The project has no selected top-level license. The following terms apply to the named upstream material.

| Material | Source terms and handling |
| --- | --- |
| NEEDLE pinned code | MIT. `official_needle.py` is a byte-preserved snapshot of `src/needle.py` at `bb2d67ed203f4ad91674b5ccdcbd02e8bbf05bd7`. Keep its adjacent [upstream MIT notice](experiments/15_needle_replication/numerical_verification/LICENSE.NEEDLE). [Pinned source](https://github.com/LocaiLabs/NEEDLE/blob/bb2d67ed203f4ad91674b5ccdcbd02e8bbf05bd7/src/needle.py) |
| Goodfire reward-hack-data | The release card does not declare a redistribution license. Keep the release payload, patch excerpts, and transcript-bearing manifests local. Credit Goodfire's paper and dataset. [Dataset](https://huggingface.co/datasets/Goodfire/reward-hack-data) · [Paper](https://arxiv.org/html/2609.19101v2) |
| HackTrace | The dataset card declares CC BY 4.0. Cite the authors and identify any changes if publishing adapted examples. Local trajectory snapshots remain excluded. [Dataset](https://huggingface.co/datasets/JH012/HackTrace-Data) |
| ImpossibleBench | The upstream implementation declares MIT. Its code license does not resolve rights for dataset inputs. Keep cached benchmark rows and grader fixtures local. [Official implementation](https://github.com/safety-research/impossiblebench) |
| School of Reward Hacks | The Center on Long-Term Risk release declares CC BY 4.0. The controlled pilots adapt task designs into static verifiers and document the modifications. [Dataset](https://huggingface.co/datasets/longtermrisk/school-of-reward-hacks) · [Adaptation notes](experiments/13_controlled_pilot/SOURCE_AUDIT.md) |
| Aria dataset, adapter, and source task fixtures | The dataset card marks the release `other` and reports that the upstream repository had no repository-level license at publication. Keep the raw archive, extracted task fixtures, and model weights local. Verify rights separately before distributing any such material. [Dataset terms](https://huggingface.co/datasets/gutenbergpbc/aria-reward-hacking#license) · [Adapter](https://huggingface.co/gutenbergpbc/qwen3-4b-rh-aria-v0_6-step-115) |
| MisTrace | The dataset card declares CC BY 4.0. Keep cached responses and annotations local and attribute the authors if reusing excerpts. [Dataset terms](https://huggingface.co/datasets/ameek/MisTrace#license) |
| Proposed refusal positive control | Its archived cohort contains dataset-derived prompt material and is excluded from Git pending separate rights verification. The verified NEEDLE mathematics does not depend on those prompts for CPU testing. [Archived specification](experiments/15_needle_replication/refusal_reproduction/POSITIVE_CONTROL.md) |

Model weights and caches remain external. Refer to the upstream model card for applicable terms. [Qwen3-4B model card](https://huggingface.co/Qwen/Qwen3-4B)
