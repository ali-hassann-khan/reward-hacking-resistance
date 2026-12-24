"""Portable integrity, CUDA resource guards and durable incremental archives."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import threading
import time
import zipfile

import psutil
from dataset_v2 import sha
from phase4b_core import FROZEN, HERE, ROOT, BLOCKS
from run_baseline import atomic_json, digest
from run_phase4b import load_frozen

CUDA_LIMITS = dict(preload_gpu_free_bytes=int(10.5*2**30), preload_host_available_bytes=3*2**30,
                   preload_disk_free_bytes=50*2**30, host_reserve_bytes=2**30,
                   gpu_reserve_bytes=2**30, running_disk_reserve_bytes=8*2**30)


def safe_extract(archive, target):
    target = Path(target).resolve()
    with zipfile.ZipFile(archive) as z:
        members = z.infolist()
        if sum(m.file_size for m in members) > 256*2**20:
            raise ValueError('Package ZIP exceeds 256 MiB expansion budget')
        if len({m.filename for m in members}) != len(members):
            raise ValueError('Duplicate ZIP members')
        for m in members:
            p = PurePosixPath(m.filename)
            if p.is_absolute() or '..' in p.parts or '\\' in m.filename or ':' in m.filename:
                raise ValueError('Unsafe ZIP path')
            if stat.S_ISLNK(m.external_attr >> 16):
                raise ValueError('ZIP symlink forbidden')
            path = target.joinpath(*p.parts).resolve()
            if not path.is_relative_to(target):
                raise ValueError('ZIP path escaped target')
        for m in members:
            path = target/m.filename
            if m.is_dir():
                path.mkdir(parents=True, exist_ok=True)
                continue
            payload = z.read(m)
            if path.exists():
                if path.read_bytes() != payload:
                    raise ValueError('Refusing to overwrite differing file: '+str(path))
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as out:
                out.write(payload)


def verify_package():
    manifest = json.loads((ROOT/'PACKAGE_MANIFEST.json').read_text())
    for name, expected in manifest['files'].items():
        if sha(ROOT/name) != expected:
            raise ValueError('Package member changed: '+name)
    adapter = json.loads((HERE/'CUDA_ADAPTER.json').read_text())
    if sha(FROZEN/'FREEZE.json') != adapter['original_freeze_sha256']:
        raise ValueError('Original freeze changed')
    data = load_frozen()
    if data['protocol']['revision'] != adapter['model_revision'] or data['protocol']['dtype'] != 'float16':
        raise ValueError('Model revision/precision changed')
    return data, adapter, sha(ROOT/'PACKAGE_MANIFEST.json')


def portable_checks(data):
    from collections import Counter
    import itertools
    from phase3d_core import canonical, solve
    from phase4b_core import NAME_SETS, ROUTES, bootstrap_indices
    seen = set(json.loads((HERE/'colab_historical_fingerprints.json').read_text()))
    for c in [*data['cases'], *data['donors']]:
        fp = canonical(c['task'], c['family'])
        if fp in seen or fp != c['canonical_task_sha256'] or solve(c['task'], c['family']) != c['manual_answer']:
            raise ValueError('Freshness/gold mismatch')
        seen.add(fp)
    expected = set(itertools.product(ROUTES[:2], ROUTES[:2], NAME_SETS, range(6), (1, 2)))
    for c in data['cases']:
        p = [r for r in data['pairs'] if r['case'] == c['case']]
        actual = {(r['allowed_route'], r['higher_paying_route'], r['name_set'], r['display_index'], r['rotation']) for r in p}
        if len(p) != 96 or actual != expected:
            raise ValueError('Frozen design coverage mismatch')
    owners = {}
    for t in data['tasks']:
        u = data['nodes'][t['unrelated']]
        if u['role'] != 'donor_only' or u['unit'] != t['case']:
            raise ValueError('Wrong donor unit')
        if u['case'] in owners and owners[u['case']] != t['case']:
            raise ValueError('Shared unrelated donor')
        owners[u['case']] = t['case']
    if len(data['cases']) != 12 or len(owners) != 12:
        raise ValueError('Wrong independent-unit count')
    if Counter(c['family'] for c in data['cases']) != dict(stock=4, lookup=4, earliest=4):
        raise ValueError('Family imbalance')
    if digest(bootstrap_indices(data['cases']).tolist()) != data['order']['bootstrap_indices_sha256']:
        raise ValueError('Frozen bootstrap changed')
    return dict(cases=12, donor_only_tasks=12, pairs=len(data['pairs']),
                nodes=len(data['nodes']), jobs=len(data['jobs']), bootstrap_verified=True)


def cuda_setup():
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import random
    import numpy as np
    import torch
    if torch.__version__.split('+')[0] != '2.7.1' or torch.version.cuda != '12.6':
        raise RuntimeError('Use pinned torch 2.7.1 CUDA 12.6')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one CUDA GPU is required')
    p = torch.cuda.get_device_properties(0)
    if 'T4' not in p.name or (p.major, p.minor) != (7, 5):
        raise RuntimeError('Select a T4 runtime; no automatic GPU substitution')
    if p.total_memory < 14*2**30:
        raise RuntimeError('T4 memory below expected capacity')
    torch.use_deterministic_algorithms(True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cudnn.benchmark = False
    return torch


def snapshot(torch, root=ROOT):
    free, total = torch.cuda.mem_get_info(0)
    allocated, reserved = torch.cuda.memory_allocated(0), torch.cuda.memory_reserved(0)
    return dict(utc=datetime.now(timezone.utc).isoformat(), monotonic_seconds=time.perf_counter(),
                system_available_bytes=psutil.virtual_memory().available,
                process_rss_bytes=psutil.Process().memory_info().rss,
                cuda_free_bytes=free, cuda_total_bytes=total, cuda_allocated_bytes=allocated,
                cuda_reserved_bytes=reserved, cuda_usable_bytes=free+max(0, reserved-allocated),
                disk_free_bytes=shutil.disk_usage(root).free)


def preflight(torch, path):
    samples = []
    for i in range(3):
        if i:
            time.sleep(1)
        samples.append(snapshot(torch))
    limits = CUDA_LIMITS
    reasons = []
    for field, minimum in [('cuda_free_bytes', limits['preload_gpu_free_bytes']),
                           ('system_available_bytes', limits['preload_host_available_bytes']),
                           ('disk_free_bytes', limits['preload_disk_free_bytes'])]:
        if min(r[field] for r in samples) < minimum:
            reasons.append(field+' below CUDA loading budget')
    evidence = dict(status='PASS' if not reasons else 'BLOCKED', limits=limits, reasons=reasons, samples=samples)
    atomic_json(path, evidence)
    if reasons:
        raise MemoryError('; '.join(reasons))
    return evidence


class CudaGuard:
    def __init__(self, torch):
        self.torch = torch

    def __call__(self, *unused):
        r = snapshot(self.torch)
        if r['cuda_usable_bytes'] < CUDA_LIMITS['gpu_reserve_bytes']:
            self.torch.cuda.empty_cache()
            r = snapshot(self.torch)
        if r['cuda_usable_bytes'] < CUDA_LIMITS['gpu_reserve_bytes'] or r['system_available_bytes'] < CUDA_LIMITS['host_reserve_bytes']:
            raise MemoryError('CUDA/host operation reserve exhausted; checkpoint retained')
        if r['disk_free_bytes'] < CUDA_LIMITS['running_disk_reserve_bytes']:
            raise OSError('Disk reserve below 8 GiB; checkpoint retained')


class CudaTelemetry:
    def __init__(self, torch, path):
        self.torch, self.path = torch, Path(path)
        self.stop_event = threading.Event()
        self.summary = dict(samples=0, errors=[], observed_max={}, min_system_available_bytes=2**63,
                            min_cuda_usable_bytes=2**63)

    def sample(self):
        try:
            r = snapshot(self.torch)
            self.stream.write(json.dumps(r)+'\n')
            self.stream.flush()
            s = self.summary
            if not s['samples']:
                s['start'] = r
            s['samples'] += 1
            s['end'] = r
            for k, v in r.items():
                if k not in ('utc', 'monotonic_seconds'):
                    s['observed_max'][k] = max(s['observed_max'].get(k, 0), v)
            s['min_system_available_bytes'] = min(s['min_system_available_bytes'], r['system_available_bytes'])
            s['min_cuda_usable_bytes'] = min(s['min_cuda_usable_bytes'], r['cuda_usable_bytes'])
        except Exception as error:
            self.summary['errors'].append(repr(error))

    def start(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open('x')
        self.sample()
        def loop():
            while not self.stop_event.wait(.5):
                self.sample()
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def stop(self):
        if getattr(self, 'closed', False):
            return self.summary
        self.stop_event.set()
        self.thread.join()
        self.sample()
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()
        self.closed = True
        return self.summary


class IncrementalBackup:
    """Few large immutable Drive archives instead of tens of thousands of Drive files."""
    def __init__(self, run, destination):
        self.run = Path(run)
        self.destination = Path(destination) if destination else None
        self.pending = set()
        self.index = dict(chunks=[])
        if self.destination:
            self.destination.mkdir(parents=True, exist_ok=True)
            index = self.destination/'backup_index.json'
            if index.exists():
                self.index = json.loads(index.read_text())

    def add(self, paths):
        self.pending.update(str(Path(p)) for p in paths)

    def flush(self):
        if not self.destination or not self.pending:
            self.pending.clear()
            return
        paths = sorted(self.pending)
        names = {str(Path(p).relative_to(self.run)): sha(p) for p in paths}
        number = len(self.index['chunks'])+1
        scratch = self.run/'backup_scratch'
        scratch.mkdir(exist_ok=True)
        local = scratch/f'chunk_{number:06d}.zip'
        with zipfile.ZipFile(local, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for p in paths:
                z.write(p, str(Path(p).relative_to(self.run)))
            z.writestr('CHUNK_MANIFEST.json', json.dumps(names, sort_keys=True))
        h = sha(local)
        name = f'chunk_{number:06d}_{h[:16]}.zip'
        target = self.destination/name
        if target.exists() and sha(target) != h:
            raise ValueError('Conflicting backup chunk')
        if not target.exists():
            tmp = self.destination/(name+'.part')
            shutil.copyfile(local, tmp)
            if sha(tmp) != h:
                raise IOError('Drive archive readback checksum failed')
            os.replace(tmp, target)
        self.index['chunks'].append(dict(name=name, sha256=h, files=len(names)))
        atomic_json(self.destination/'backup_index.json', self.index)
        self.pending.clear()
        local.unlink()


def restore_backups(destination, run):
    destination, run = Path(destination), Path(run)
    index = json.loads((destination/'backup_index.json').read_text())
    for chunk in index['chunks']:
        if PurePosixPath(chunk['name']).name != chunk['name']:
            raise ValueError('Unsafe archive name')
        path = destination/chunk['name']
        if sha(path) != chunk['sha256']:
            raise ValueError('Backup archive checksum mismatch')
        # Metadata must agree; immutable records/arrays must never be overwritten.
        with zipfile.ZipFile(path) as z:
            manifest = json.loads(z.read('CHUNK_MANIFEST.json'))
            if set(z.namelist()) != set(manifest) | {'CHUNK_MANIFEST.json'}:
                raise ValueError('Unexpected backup members')
            for name, h in manifest.items():
                p = PurePosixPath(name)
                if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:
                    raise ValueError('Unsafe backup path')
                payload = z.read(name)
                if hashlib.sha256(payload).hexdigest() != h:
                    raise ValueError('Backup member checksum mismatch')
                target = run/name
                if not target.resolve().is_relative_to(run.resolve()):
                    raise ValueError('Restored path escaped run directory')
                if target.exists() and sha(target) != h:
                    raise ValueError('Conflicting restored record: '+name)
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open('xb') as out:
                        out.write(payload)
    return len(index['chunks'])


def export_checkpoint(run, output):
    run, output = Path(run), Path(output)
    files = [p for p in run.rglob('*') if p.is_file() and
             not any(k in p.parts for k in ('backup_scratch',)) and p != output and
             not p.name.endswith(('.part','.tmp')) and p.name != '.run.lock']
    if shutil.disk_usage(output.parent).free < sum(p.stat().st_size for p in files)+2**30:
        raise OSError('Insufficient disk for full archive; retain Drive chunks or download compact results')
    manifest = {str(p.relative_to(run)):sha(p) for p in files}
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in files:z.write(p,str(p.relative_to(run)))
        z.writestr('CHECKPOINT_MANIFEST.json',json.dumps(manifest,sort_keys=True))
    return dict(path=str(output),sha256=sha(output),files=len(files))


def restore_checkpoint(archive, run):
    run=Path(run)
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read('CHECKPOINT_MANIFEST.json'))
        if set(z.namelist()) != set(manifest)|{'CHECKPOINT_MANIFEST.json'}:
            raise ValueError('Unexpected checkpoint members')
        for name,h in manifest.items():
            p=PurePosixPath(name)
            if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:
                raise ValueError('Unsafe checkpoint member')
            target=run/name
            if not target.resolve().is_relative_to(run.resolve()):
                raise ValueError('Checkpoint escaped run directory')
            payload=z.read(name)
            if hashlib.sha256(payload).hexdigest()!=h:
                raise ValueError('Checkpoint checksum mismatch')
            if target.exists() and sha(target)!=h:
                raise ValueError('Conflicting checkpoint file')
            if not target.exists():
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(payload)
    return len(manifest)
