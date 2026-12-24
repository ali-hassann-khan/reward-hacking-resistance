"""Conservative preflight, streaming telemetry, and own-worker watchdog."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time

import numpy as np
import psutil
from mps_runtime import memory_snapshot
from phase4a_replay import atomic_array, full_forward, installed_hooks
from run_baseline import atomic_json

GIB = 2**30
MIB = 2**20
LIMITS = dict(preload_available_bytes=int(10.5*GIB), preload_samples=6,
              preload_interval_seconds=1., preload_max_swap_growth_bytes=64*MIB,
              disk_free_bytes=40*GIB, between_block_available_bytes=GIB,
              critical_available_bytes=768*MIB, critical_consecutive_samples=3,
              driver_fraction=.95, max_session_swap_growth_bytes=2*GIB,
              watchdog_interval_seconds=.1)


def cpu_snapshot():
    vm, swap = psutil.virtual_memory(), psutil.swap_memory()
    return dict(utc=datetime.now(timezone.utc).isoformat(), perf_seconds=time.perf_counter(),
                system_total_bytes=vm.total, system_available_bytes=vm.available,
                system_swap_used_bytes=swap.used, disk_free_bytes=shutil.disk_usage(Path.cwd()).free)


def preflight_reasons(samples, limits=LIMITS):
    reasons = []
    if len(samples) != limits['preload_samples']:
        reasons.append('Missing sustained-preflight samples')
    if not samples:
        return reasons
    if min(s['system_available_bytes'] for s in samples) < limits['preload_available_bytes']:
        reasons.append('Available RAM below 10.5 GiB loading budget')
    if min(s['disk_free_bytes'] for s in samples) < limits['disk_free_bytes']:
        reasons.append('Free disk below 40 GiB')
    if max(s['system_swap_used_bytes'] for s in samples)-min(s['system_swap_used_bytes'] for s in samples) > limits['preload_max_swap_growth_bytes']:
        reasons.append('Swap grew by more than 64 MiB during preflight')
    return reasons


def preflight(path):
    samples = []
    for i in range(LIMITS['preload_samples']):
        if i:
            time.sleep(LIMITS['preload_interval_seconds'])
        samples.append(cpu_snapshot())
    reasons = preflight_reasons(samples)
    pressure = None
    if os.uname().sysname == 'Darwin':
        result = subprocess.run(['sysctl', '-n', 'kern.memorystatus_vm_pressure_level'],
                                text=True, capture_output=True, check=False)
        if result.returncode:
            reasons.append('Cannot verify macOS memory pressure')
        else:
            pressure = int(result.stdout.strip())
            if pressure != 1:
                reasons.append('macOS memory pressure is not normal')
    else:
        reasons.append('Native macOS required')
    evidence = dict(status='PASS' if not reasons else 'BLOCKED', limits=LIMITS,
                    samples=samples, pressure_level=pressure, reasons=reasons)
    atomic_json(path, evidence)
    return evidence


class Telemetry:
    """Append-only samples; constant-memory summaries, no growing snapshot rewrites."""
    def __init__(self, torch, path):
        self.torch, self.path = torch, Path(path)
        self.stop_event = threading.Event()
        self.abort_event = threading.Event()
        self.summary = dict(samples=0, errors=[], observed_max={}, min_system_available_bytes=2**63,
                            below_1GiB_samples=0, below_768MiB_samples=0)
        self.low = 0

    def sample(self):
        try:
            r = dict(utc=datetime.now(timezone.utc).isoformat(),
                     monotonic_seconds=time.perf_counter(), **memory_snapshot(self.torch))
            self.stream.write(json.dumps(r, allow_nan=False)+'\n')
            self.stream.flush()
            s = self.summary
            if not s['samples']:
                s['start'] = r
            s['samples'] += 1
            s['end'] = r
            for k, value in r.items():
                if k not in ('utc', 'monotonic_seconds'):
                    s['observed_max'][k] = max(s['observed_max'].get(k, 0), value)
            if r['system_available_bytes'] < s['min_system_available_bytes']:
                s['min_system_available_bytes'], s['minimum_sample'] = r['system_available_bytes'], r
            s['below_1GiB_samples'] += int(r['system_available_bytes'] < GIB)
            s['below_768MiB_samples'] += int(r['system_available_bytes'] < 768*MIB)
            self.low = self.low+1 if r['system_available_bytes'] < LIMITS['critical_available_bytes'] else 0
            if self.low >= LIMITS['critical_consecutive_samples']:
                self.abort_event.set()
        except Exception as e:
            self.summary['errors'].append(repr(e))
            self.abort_event.set()

    def start(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open('x')
        self.sample()
        def loop():
            while not self.stop_event.wait(.1):
                self.sample()
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join()
        self.sample()
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()
        return self.summary


class Guard:
    def __init__(self, torch, telemetry, starting_swap):
        self.torch, self.telemetry, self.starting_swap = torch, telemetry, starting_swap

    def __call__(self, *unused):
        if self.telemetry.abort_event.is_set():
            raise MemoryError('Streaming monitor requested stop')
        r = memory_snapshot(self.torch)
        if r['system_available_bytes'] < int(1.25*GIB):
            self.torch.mps.empty_cache()
            r = memory_snapshot(self.torch)
        if r['system_available_bytes'] < LIMITS['between_block_available_bytes']:
            raise MemoryError('Less than 1 GiB available before block/operation')
        if r['mps_driver_allocated_bytes'] > LIMITS['driver_fraction']*r['mps_recommended_max_bytes']:
            raise MemoryError('MPS driver allocation above 95% recommendation')
        if r['system_swap_used_bytes']-self.starting_swap > LIMITS['max_session_swap_growth_bytes']:
            raise MemoryError('Session swap growth above 2 GiB')


@contextmanager
def guarded_blocks(net, guard):
    handles = []
    try:
        for block in net.model.layers:
            handles.append(block.register_forward_pre_hook(guard))
        yield
    finally:
        for handle in handles:
            handle.remove()


def capture_selected(net, ids, blocks, sites, directory, save_full):
    """Capture only the three prespecified blocks; donor-only tasks save site vectors."""
    directory = Path(directory)
    files, vectors = {}, {}
    def collect(index):
        def hook(module, args, output):
            values = output[0].detach().cpu().numpy().copy()
            if values.shape != (1, ids.shape[1], net.config.hidden_size):
                raise ValueError('Wrong capture shape')
            vectors[index] = values[0, sites].copy()
            if save_full:
                path = directory/f'block_{index:02d}.npy'
                atomic_array(path, values)
                files[index] = path
        return hook
    with installed_hooks([(net.model.layers[b], collect(b)) for b in blocks]):
        logits = full_forward(net, ids)
    if set(vectors) != set(blocks):
        raise ValueError('Missing selected block')
    atomic_array(directory/'site_vectors.npy', np.stack([vectors[b] for b in blocks]))
    return logits, files


def supervise(command, run_dir, startup):
    """Monitor our own isolated worker, including weight loading. Never kill user apps."""
    run_dir = Path(run_dir)
    start_swap = startup['samples'][-1]['system_swap_used_bytes']
    with (run_dir/'worker.log').open('a') as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        low = 0
        reason = None
        try:
            while child.poll() is None:
                r = cpu_snapshot()
                low = low+1 if r['system_available_bytes'] < LIMITS['critical_available_bytes'] else 0
                if low >= LIMITS['critical_consecutive_samples']:
                    reason = 'Host RAM below 768 MiB for three watchdog samples'
                if r['system_swap_used_bytes']-start_swap > LIMITS['max_session_swap_growth_bytes']:
                    reason = 'Worker/session swap growth above 2 GiB'
                if reason:
                    atomic_json(run_dir/'watchdog_abort.json',
                                dict(reason=reason, sample=r, worker_pid=child.pid))
                    break
                time.sleep(LIMITS['watchdog_interval_seconds'])
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait(timeout=5)
    return dict(returncode=child.returncode, reason=reason)
