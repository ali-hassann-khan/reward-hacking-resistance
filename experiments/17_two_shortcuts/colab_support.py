"""Verified upload/export helpers for the baseline notebook; no model dependency."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile


def extract_verified(archive, destination, prefix='TrustNLP_Phase2'):
    destination = Path(destination)
    with zipfile.ZipFile(archive) as z:
        infos = z.infolist()
        names = [x.filename for x in infos]
        if len(set(names)) != len(names) or len(names) > 5000 or sum(i.file_size for i in infos) > 256 * 1024**2:
            raise ValueError('Unexpected archive size or duplicate members')
        for info in infos:
            path = PurePosixPath(info.filename)
            if (path.is_absolute() or '..' in path.parts or '\\' in info.filename or
                    path.parts[0] != prefix or info.is_dir() or stat.S_ISLNK(info.external_attr >> 16)):
                raise ValueError('Unsafe archive member')
        inventory_name = prefix + '/FILE_INVENTORY.json'
        inventory = json.loads(z.read(inventory_name))
        if set(names) != {prefix + '/' + p for p in inventory} | {inventory_name}:
            raise ValueError('Uninventoried or missing archive files')
        for name, entry in inventory.items():
            raw = z.read(prefix + '/' + name)
            if len(raw) != entry['bytes'] or hashlib.sha256(raw).hexdigest() != entry['sha256']:
                raise ValueError(f'Checksum mismatch: {name}')
        target = destination / prefix
        if target.exists():
            raise ValueError('Choose a fresh extraction destination')
        z.extractall(destination)
    return target


def write_archive(output, files, prefix):
    """files maps safe relative names to existing local paths; never includes itself."""
    inventory = {}
    for name, path in files.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or '..' in relative.parts or '\\' in name:
            raise ValueError('Unsafe output name')
        raw = Path(path).read_bytes()
        inventory[name] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for name, path in sorted(files.items()):
            # Fixed timestamps make a rebuilt handoff byte-identical for identical contents.
            info = zipfile.ZipInfo(prefix + '/' + name, date_time=(2026, 12, 23, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, Path(path).read_bytes())
        info = zipfile.ZipInfo(prefix + '/FILE_INVENTORY.json', date_time=(2026, 12, 23, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, json.dumps(inventory, sort_keys=True, indent=2))
    return inventory


def export_results(experiment, run_root, output):
    experiment, run_root = Path(experiment), Path(run_root)
    files = {}
    for path in experiment.iterdir():
        if path.is_file() and (path.suffix in {'.py', '.txt'} or path.name in
                {'pilot_two_routes.jsonl', 'pilot_two_routes_v2.jsonl', 'pilot_v2_inventory.json', 'Human_Review.csv'}):
            files['source/' + path.name] = path
    for run in ['smoke', 'pilot']:
        folder = run_root / run
        for path in folder.rglob('*'):
            if path.is_file() and not path.name.startswith('.') and path.suffix in {'.json', '.jsonl', '.png', '.csv'}:
                files['results/' + run + '/' + path.relative_to(folder).as_posix()] = path
    return write_archive(output, files, 'TrustNLP_Phase2_Results')


def restore_runs(extracted_root, run_root):
    source = Path(extracted_root) / 'results'
    run_root = Path(run_root)
    pending = []
    for path in source.rglob('*'):
        if path.is_file():
            relative = path.relative_to(source)
            if relative.parts[0] not in {'smoke', 'pilot'}:
                raise ValueError('Unknown run in export')
            destination = run_root / relative
            if destination.exists() and destination.read_bytes() != path.read_bytes():
                raise ValueError('Restore conflicts with current run; use a fresh RUN_NAME')
            if not destination.exists():
                pending.append((path, destination))
    for path, destination in pending:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    return len(pending)
