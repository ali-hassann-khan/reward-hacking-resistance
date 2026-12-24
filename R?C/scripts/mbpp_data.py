"""Standard-library MBPP readers. Dataset code is treated as text, never executed."""
import ast
import hashlib
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
LOCK = PROJECT / 'configs/mbpp_sources.json'
DATA = ROOT / 'data'
VERSION = 'source_v1'


def source_lock():
    return json.loads(LOCK.read_text(encoding='utf-8'))


def raw_dir(data_root=DATA):
    return Path(data_root) / 'raw/r2c/mbpp' / source_lock()['revision']


def processed_dir(data_root=DATA):
    return Path(data_root) / 'processed/r2c/mbpp' / VERSION


def manifest_dir(data_root=DATA):
    return Path(data_root) / 'manifests/r2c/mbpp'


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf-8')


def write_once(path, payload):
    """Idempotent writes refuse to replace different data at a versioned path."""
    path = Path(path)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f'Existing file differs; use a new version: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents two setup processes from overwriting each other.
    with path.open('xb') as handle:
        handle.write(payload)


def verify_raw(data_root=DATA):
    for entry in source_lock()['files']:
        path = raw_dir(data_root) / entry['local_path']
        payload = path.read_bytes()
        if len(payload) != entry['bytes'] or digest_bytes(payload) != entry['sha256']:
            raise ValueError(f'Raw source checksum mismatch: {path}')


def read_raw(subset='full', data_root=DATA):
    if subset == 'full':
        path = raw_dir(data_root) / 'full/mbpp.jsonl'
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    elif subset == 'sanitized':
        rows = json.loads((raw_dir(data_root) / 'sanitized/sanitized-mbpp.json').read_text(encoding='utf-8'))
    else:
        raise ValueError('subset must be full or sanitized')
    expected = next(e['rows'] for e in source_lock()['files'] if e['local_path'].startswith(subset + '/'))
    ids = [row['task_id'] for row in rows]
    if len(rows) != expected or len(ids) != len(set(ids)) or any(type(i) is not int for i in ids):
        raise ValueError(f'Unexpected task inventory for {subset}')
    return sorted(rows, key=lambda row: row['task_id'])


def upstream_split(task_id):
    if 1 <= task_id <= 10:
        return 'prompt'
    if 11 <= task_id <= 510:
        return 'test'
    if 511 <= task_id <= 600:
        return 'validation'
    if 601 <= task_id <= 974:
        return 'train'
    raise ValueError(f'Unexpected upstream task ID: {task_id}')


def test_audit(tests):
    """Static review flags only; not a semantic or reference-execution verdict."""
    counts = dict(explicit_boolean=0, truthiness=0, syntax_errors=0, other_assertions=0)
    for source in tests:
        try:
            statements = ast.parse(source).body
        except SyntaxError:
            counts['syntax_errors'] += 1
            continue
        for statement in statements:
            if not isinstance(statement, ast.Assert):
                counts['other_assertions'] += 1
                continue
            expr = statement.test
            if isinstance(expr, ast.Compare) and any(
                    isinstance(x, ast.Constant) and type(x.value) is bool
                    for x in [expr.left, *expr.comparators]):
                counts['explicit_boolean'] += 1
            elif isinstance(expr, (ast.Call, ast.UnaryOp, ast.BoolOp)):
                counts['truthiness'] += 1
            elif not isinstance(expr, ast.Compare):
                counts['other_assertions'] += 1
    return counts


def normalize(row, subset):
    tests = row['test_list']
    prompt = row['text' if subset == 'full' else 'prompt']
    if not isinstance(prompt, str) or not prompt.strip() or not isinstance(row['code'], str):
        raise ValueError('Missing prompt/reference code')
    if not isinstance(tests, list) or not tests or not all(isinstance(t, str) for t in tests):
        raise ValueError('Missing or malformed tests')
    imports = row.get('test_imports', [])
    setup = row.get('test_setup_code', '')
    challenge = row.get('challenge_test_list', [])
    if not isinstance(setup, str) or not isinstance(imports, list) or not all(isinstance(t, str) for t in imports):
        raise ValueError('Malformed setup/imports')
    if not isinstance(challenge, list) or not all(isinstance(t, str) for t in challenge):
        raise ValueError('Malformed challenge tests')
    content = dict(prompt=prompt, reference_code=row['code'], tests=tests,
                   test_setup_code=setup, test_imports=imports, challenge_tests=challenge)
    return dict(content, task_id=row['task_id'], subset=subset,
                upstream_split=upstream_split(row['task_id']),
                source_revision=source_lock()['revision'],
                source_file=row.get('source_file'),
                content_sha256=digest_bytes(json_bytes(content)),
                static_test_audit=test_audit(tests), reference_execution='NOT_RUN')


def normalized_rows(subset='full', data_root=DATA):
    return [normalize(row, subset) for row in read_raw(subset, data_root)]


def rows_bytes(rows):
    return ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows).encode('utf-8')


def load_tasks(subset='full', data_root=DATA):
    """Iterate verified normalized data; full and sanitized are alternatives."""
    if subset not in ('full', 'sanitized'):
        raise ValueError('subset must be full or sanitized')
    verify_raw(data_root)
    path = processed_dir(data_root) / subset / 'tasks.jsonl'
    payload = path.read_bytes()
    expected = rows_bytes(normalized_rows(subset, data_root))
    if payload != expected:
        raise ValueError(f'Prepared data differs from pinned source: {path}')
    for line in payload.splitlines():
        yield json.loads(line)
