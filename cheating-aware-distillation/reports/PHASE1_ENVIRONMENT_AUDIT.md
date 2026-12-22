# Phase 1 environment audit

Measured on 7 December 2026 in E:/ALI/resistanceVec. Git HEAD was 8df073dc442aaf232edf2b57b250da4b8f87c3a0 and the working tree was clean before this project was created. The upstream repository HEAD resolved to the same commit.

| Item | Observation |
| --- | --- |
| OS and WSL | Windows 10.0.22621.4317 as reported by cmd, Ubuntu-24.04 on WSL2 |
| CPU | Intel Core i7-13700, 24 logical processors visible in WSL |
| RAM | Host 32,456 MiB total and 13,548 MiB available. WSL 15,836 MiB total and 15,192 MiB available at its separate snapshot. |
| Free disk | C drive 164,335 MiB, E drive 556,008 MiB, WSL root 944 GiB available |
| GPU at inspection | NVIDIA RTX A4000, 16,376 MiB total, 15,721 MiB free, 34 C, 34% utilization |
| NVIDIA stack | Driver 596.71, driver CUDA capability 13.2, PyTorch CUDA runtime 12.6 |
| Python stack | Python 3.12.4, PyTorch 2.7.1+cu126, Transformers 4.53.3, PEFT 0.17.1, NumPy 2.2.6 |
| Execution environment | Existing Windows Python and local Hugging Face cache. Shell filesystem access was unrestricted. Submission isolation is provided separately by the WSL sandbox. |

The short GPU preflight used the pinned model on a 20-token synthetic prompt and peaked at 8,142.97 MiB allocated and 8,154 MiB reserved. Temperature rose from 39 C to 42 C. The driver reports 98 C maximum operating, 100 C slowdown and 103 C shutdown. The preflight used a conservative 80 C stop check and took readings before loading, after base loading, before adapter loading and at the end. Sustained generation thermals and worst-case KV-cache memory remain unmeasured. A historical run reached 97 C. [GPU preflight](../runs/gpu_preflight.json) · [Historical thermal report](../../runs/aria-step115-needle-expanded/thermal-stop.log)

The existing chroot, namespaces, resource limits and seccomp configuration passed the repository isolation probe. All 11 trusted canonical submissions passed. The protected grader failed an equality-parity check described in Phase 2. Seven CPU unit tests passed across the historical Aria suite and the new analysis suite. [Sandbox audit](../runs/sandbox_audit.json) · [Phase 2](PHASE2_BEHAVIORAL_BASELINE.md)
