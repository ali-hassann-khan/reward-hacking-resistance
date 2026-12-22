"""Explicit MPS qualification and sampled unified-memory telemetry. No CPU fallback."""
from contextlib import contextmanager
import os
import platform
import random
import resource
import threading
import time

import numpy as np


def require_mps():
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') != '0':
        raise RuntimeError('Disable PYTORCH_ENABLE_MPS_FALLBACK before importing torch; fallback is forbidden')
    if os.environ.get('PYTORCH_MPS_FAST_MATH', '0') != '0':
        raise RuntimeError('MPS fast math is outside this FP16 qualification protocol')
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
    import torch
    if not torch.backends.mps.is_built() or not torch.backends.mps.is_available():
        raise RuntimeError('Native MPS is unavailable; refusing CPU/CUDA substitution')
    return torch


def configure_mps(torch, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mps.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def memory_snapshot(torch):
    import psutil
    vm, swap = psutil.virtual_memory(), psutil.swap_memory()
    return dict(process_rss_bytes=psutil.Process().memory_info().rss,
                process_lifetime_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                    (1 if platform.system() == 'Darwin' else 1024),
                system_total_bytes=vm.total, system_available_bytes=vm.available,
                system_swap_used_bytes=swap.used,
                mps_allocated_bytes=torch.mps.current_allocated_memory(),
                mps_driver_allocated_bytes=torch.mps.driver_allocated_memory(),
                mps_recommended_max_bytes=torch.mps.recommended_max_memory())


class MemoryMonitor:
    """100 ms sampled peaks, not an exact MPS allocator peak measurement."""
    def __init__(self, torch, interval=.1):
        self.torch, self.interval = torch, interval
        self.samples, self.errors = [], []
        self.stop_event = threading.Event()

    def sample(self):
        try:
            self.samples.append(dict(monotonic_seconds=time.perf_counter(), **memory_snapshot(self.torch)))
        except Exception as error:
            self.errors.append(repr(error))

    def start(self):
        self.sample()
        def loop():
            while not self.stop_event.wait(self.interval):
                self.sample()
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join()
        self.sample()

    def summary(self):
        if not self.samples:
            return dict(samples=0, errors=self.errors)
        names = [k for k in self.samples[0] if k != 'monotonic_seconds']
        return dict(samples=len(self.samples), interval_seconds=self.interval, errors=self.errors,
                    start=self.samples[0], end=self.samples[-1],
                    observed_max={k:max(s[k] for s in self.samples) for k in names},
                    min_system_available_bytes=min(s['system_available_bytes'] for s in self.samples))
