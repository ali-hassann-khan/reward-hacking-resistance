"""Read-only source/artifact inventory; write a new private audit JSON on request."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = [
    'runs/resistance-exploratory-qwen3-4b/directions.npz',
    'runs/resistance-exploratory-qwen3-4b/summary.json',
    'runs/resistance-exploratory-qwen3-4b/model.json',
    'runs/goodfire-phase3-qwen3-4b/cheating_vectors.npz',
    'runs/goodfire-phase3-qwen3-4b/extraction_manifest.json',
    'runs/goodfire-phase3-qwen3-4b/model.json',
    'runs/goodfire-phase3-qwen3-4b/summary.json',
    'runs/static-fixed-vectors-qwen3-4b/components.npz',
    'runs/static-fixed-vectors-qwen3-4b/audit.json',
    'runs/static-fixed-vectors-qwen3-4b/summary.json',
    'runs/static-resistance-qwen3-4b/manifest.json',
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    tracked = subprocess.check_output(['git', 'ls-files'], cwd=ROOT, text=True).splitlines()
    entries = []
    imports = Counter()
    for name in tracked:
        path = ROOT / name
        raw = path.read_bytes()
        row = dict(path=name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        if path.suffix == '.py':
            text = raw.decode('utf-8-sig')
            tree = ast.parse(text, filename=name)
            row.update(docstring=ast.get_docstring(tree),
                       functions=[n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))],
                       hooks=[dict(line=i, text=line.strip()) for i, line in enumerate(text.splitlines(), 1)
                              if 'register_forward' in line or 'down_proj' in line])
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.update(n.name.split('.')[0] for n in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports[node.module.split('.')[0]] += 1
        entries.append(row)
    # Inventory ignored arrays too, excluding environment and Git internals.
    arrays = []
    for folder in [ROOT / 'runs', ROOT / 'data', ROOT / 'experiments']:
        for path in folder.rglob('*'):
            if path.is_file() and path.suffix in {'.npz', '.npy', '.pt', '.pth', '.safetensors'}:
                arrays.append(str(path.relative_to(ROOT)))
    result = dict(head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  branch=subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip(),
                  tracked_files=len(entries), python_ast_parsed=sum(x['path'].endswith('.py') for x in entries),
                  imported_modules=dict(imports), files=entries, saved_arrays=arrays,
                  historical_requirements={p: (ROOT / p).is_file() for p in EXPECTED},
                  selected_source='B: constructed proxies planned; not fitted',
                  original_pair_reuse='UNVERIFIED: source arrays and run manifests unavailable')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k not in {'files', 'imported_modules'}}, indent=2))


if __name__ == '__main__':
    main()
