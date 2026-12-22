"""Package audited CPU setup with the starter's folder structure; exclude private runs.

This is an internal handoff package. The bundled old notebook only supports experiment 16.
No experiment-17 inference notebook is supplied or implied by this package.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    starter = ROOT / 'runs/phase1_inputs/TrustNLP_Start'
    files = {Path(name): starter / name for name in ['CODEX_PROMPTS.md', 'coling.md', 'TrustNLP_Pilot.ipynb']}
    for folder in ['16_permission_score', '17_two_shortcuts']:
        directory = ROOT / 'experiments' / folder
        for path in directory.rglob('*'):
            relative = path.relative_to(directory)
            if (path.is_file() and not any(t in {'runs', '__pycache__'} for t in relative.parts)
                    and path.suffix in {'.py', '.md', '.json', '.jsonl', '.csv', '.txt'}):
                if path.suffix == '.jsonl' and path.name not in {'pilot.jsonl', 'dev.jsonl', 'pilot_two_routes.jsonl'}:
                    raise ValueError(f'Unapproved dataset: {path}')
                files[path.relative_to(ROOT)] = path
    inventory = {str(name): dict(bytes=path.stat().st_size,
                 sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for name, path in sorted(files.items())}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.output, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for name, path in sorted(files.items()):
            z.write(path, str(Path('TrustNLP_Start') / name))
        z.writestr('TrustNLP_Start/FILE_INVENTORY.json', json.dumps(inventory, indent=2))
    with zipfile.ZipFile(a.output) as z:
        if z.testzip() is not None:
            raise ValueError('Archive integrity check failed')
        for name, info in inventory.items():
            if hashlib.sha256(z.read('TrustNLP_Start/' + name)).hexdigest() != info['sha256']:
                raise ValueError('Packaged checksum mismatch')
    print(json.dumps(dict(path=str(a.output), files=len(inventory),
                         sha256=hashlib.sha256(a.output.read_bytes()).hexdigest()), indent=2))


if __name__ == '__main__':
    main()
