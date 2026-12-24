# Phase 4B — standalone free-Colab T4 package

Deliverables at repository root:

- Phase4B_Colab_T4.ipynb: embeds the complete frozen source/input payload.
- TrustNLP_Phase4B_Colab_T4.zip: upload archive containing that notebook, the
  identical payload ZIP, checksum and short instructions.

Open the notebook in Colab, select a T4 GPU and run cells in order. No repository
clone, Mac paths or historical run folders are required. Public Qwen3-4B weights
download at the exact frozen revision only when the model-download cell runs.
Model weights and historical experiment arrays are not included in the ZIP.

The original phase4b_v1 protocol, FREEZE, data, donor assignments, all job/task
IDs, numerical tolerances, primary endpoint and bootstrap implementation remain
byte-for-byte unchanged. CUDA_ADAPTER.json records the explicit backend migration
from unified-memory MPS to separate host RAM/CUDA VRAM. Original experimental
source hashes and the original CPU qualification evidence are included unchanged.
The portable report audits this CUDA run, not absent historical Mac arrays.

Runtime: T4 only; FP16 only; batch 1; eager attention; no thinking, quantization,
CPU offload or automatic device substitution. Torch 2.7.1 CUDA 12.6 and Transformers
4.53.3 are pinned. TF32 and FP16 reduced-precision reductions are disabled;
deterministic operations and CUBLAS_WORKSPACE_CONFIG=:4096:8 are recorded.

The CUDA adapter loads the explicit Qwen3ForCausalLM class from the same pinned
Transformers version. This bypasses AutoModel's unrelated configuration registry;
model weights, Qwen implementation, precision and inference settings are unchanged.
Setup removes optional timm along with torchvision and checks the Qwen import in
a fresh process before downloading weights. A CPU regression test loads and
replays a locally saved tiny random Qwen while forbidding vision imports and
AutoModel registry enumeration.

If an earlier notebook fails with Gemma3nConfig -> timm -> missing torchvision
at LOADING with zero baselines/patches, run this in a new Colab cell:

```python
import subprocess, sys
subprocess.check_call([sys.executable, '-m', 'pip', 'uninstall', '-y', 'timm'])
```

Then rerun the mandatory numerical QA cell. Keep the same notebook/package to
retain its checkpoint signature and downloaded model cache. Do not edit signed
package files or relax QA. The rebuilt notebook has a new package identity and
separate checkpoint namespace; never mix records between package versions.

CUDA preflight requires 10.5 GiB free VRAM, 3 GiB available host RAM and 50 GiB free
disk before loading. Runtime guards require 1 GiB usable GPU and available host
reserve, plus 8 GiB disk reserve. A supervisor monitors host loading pressure.
The original MPS limits remain preserved in the original protocol rather than
being silently rewritten. Host/VRAM telemetry and software/driver details are saved.

A mandatory QA-only stage uses the frozen representative pairs: 24 baseline
prefills, 144 matched suffix forwards, 144 ordinary full-hook forwards and 72
identity replays. It must meet the original 1e-4 logit and 1e-6 probability bounds.
It introduces no new experimental conditions or participants and never enters
the primary estimand. Canonical capture/job order is unchanged.

The full-grid cell re-runs QA in its fresh worker before canonical inference.
On compatible resume, saved representative baseline logits and exact residual
arrays are compared against fresh captures; numerical drift stops the run.
GPU UUID/driver can differ across Colab sessions only subject to requalification;
model, package and core software signatures must match. No MPS/CUDA numerical
equivalence is claimed.

Work stays on local SSD. Optional Drive persistence writes immutable incremental
ZIP chunks with per-file hashes, archive checksums and readback validation.
It does not put tens of thousands of small files or model weights on Drive.
Restore uses the saved archive index; incomplete/unindexed uploads are ignored.
Without Drive, checkpoints survive only for the lifetime of that VM unless the
optional full checkpoint ZIP is downloaded. Use the same package when resuming.
Do not rerun the original MPS --cpu-checks command in Colab: its immutable evidence
is bundled. Use the notebook's separate portable CPU tests.

On completion the notebook independently audits all raw vocabularies and caches,
uses the unchanged paired case bootstrap, exports publication PDF/PNG figures and
downloads a compact result ZIP. Full raw checkpoints are optionally downloadable
for manual resume. Result CIs are never generated from an incomplete grid.

Local validation can exercise package integrity, all design factors, archive
recovery, the exact QA code on a tiny random CPU Qwen, and notebook syntax/schema.
It cannot certify T4 execution: the real-model CUDA gate must run in Colab.
No real Qwen3-4B inference is performed by the notebook/package builder.

Free Colab GPU assignment and runtime lifetime are not guaranteed. Automatic
checkpoint restoration accommodates ordinary interruptions; no keep-alive,
remote-control, or quota-bypass mechanism is provided.

Sources:
[Colab FAQ](https://research.google.com/colaboratory/faq.html),
[official PyTorch 2.7.1 CUDA wheels](https://pytorch.org/get-started/previous-versions/).

No vector fitting, layer searching, changed experimental design or final evaluation.
