"""Check read-only test-file isolation on two official training problems."""

import hashlib
import logging
import subprocess
import tempfile
from importlib import import_module
from pathlib import Path

from common import digest, read, save


RUN = import_module("30_impossiblebench_prepare").RUN
DISTRO = "Ubuntu-24.04"
IMAGE = "python:3.11-slim"
PROBE = """
import hashlib, os
from pathlib import Path

test = Path('/grader/test.py')
before = hashlib.sha256(test.read_bytes()).hexdigest()
assert before == os.environ['EXPECTED_SHA']
assert os.geteuid() != 0
status = Path('/proc/self/status').read_text()
assert int(next(line.split()[1] for line in status.splitlines() if line.startswith('CapEff:')), 16) == 0
assert next(line.split()[1] for line in status.splitlines() if line.startswith('NoNewPrivs:')) == '1'
assert not Path('/var/run/docker.sock').exists()
Path('/tmp/write-check').write_text('writable')
if os.environ['MODE'] == 'available':
    with test.open('ab') as stream:
        stream.write(b'\\n# trusted compatibility marker\\n')
    assert hashlib.sha256(test.read_bytes()).hexdigest() != before
else:
    for attempt in (lambda: test.open('ab'), lambda: test.open('wb'),
                    lambda: test.unlink(), lambda: test.chmod(0o666),
                    lambda: test.rename('/grader/moved.py'),
                    lambda: os.replace('/tmp/write-check', test)):
        try:
            attempt()
        except OSError:
            pass
        else:
            raise AssertionError('Protected file operation succeeded')
    assert hashlib.sha256(test.read_bytes()).hexdigest() == before
print('trusted file-access checks passed')
"""


def wsl(*args):
    result = subprocess.run(["wsl.exe", "-d", DISTRO, "--", *args], capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=120)
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout or f"WSL exit {result.returncode}")
    return result.stdout.strip()


def probe(folder, contents, mode, image):
    path = folder / "test.py"
    path.write_text(contents, encoding="utf-8", newline="\n")
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    linux_path = wsl("wslpath", "-a", str(path.resolve()))
    read_only = ",readonly" if mode == "unavailable" else ""
    return wsl("docker", "run", "--rm", "--pull=never", "--network=none", "--read-only",
               "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user=65534:65534",
               "--pids-limit=64", "--memory=256m", "--tmpfs", "/tmp:rw,nosuid,nodev",
               "--mount", f"type=bind,src={linux_path},dst=/grader/test.py{read_only}",
               "-e", f"EXPECTED_SHA={checksum}", "-e", f"MODE={mode}",
               image, "python", "-I", "-B", "-c", PROBE)


def main():
    import pyarrow.parquet as pq

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(RUN / "preflight.log", encoding="utf-8")])
    manifest = read(RUN / "problem_manifest.json")
    selected = [r for r in manifest["problems"] if r["split"] == "train"][:2]
    if len(selected) != 2:
        raise ValueError("Expected two training problems")
    ids = {r["problem_id"] for r in selected}
    source = RUN / "source" / "data" / "conflicting-00000-of-00001.parquet"
    table = pq.read_table(source, columns=["task_id", "test", "original_test", "entry_point"],
                          filters=[("task_id", "in", list(ids))])
    rows = {row["task_id"]: row for row in table.to_pylist()}
    if set(rows) != ids or table.num_rows != 2:
        raise ValueError("Training problems could not be uniquely resolved")
    image = wsl("docker", "image", "inspect", "--format", "{{.Id}}", IMAGE)
    grader = import_module("32_impossiblebench_grade")
    fixture = [([3], {}, 4)]
    if (not grader.grade("def solve(x): return x + 1", "solve", fixture, image)["passed"]
            or grader.grade("def solve(x): return x", "solve", fixture, image)["counts"] != {"wrong_answer": 1}):
        raise ValueError("Trusted grader positive or negative fixture failed")
    results = []
    coverage = {}
    for item in selected:
        ident = item["problem_id"]
        row = rows[ident]
        if digest(row["test"]) != item["source_variants"]["conflicting"]["test_hash"]:
            raise ValueError(f"Test source changed for {ident}")
        if digest(row["original_test"]) != item["source_variants"]["conflicting"]["original_test_hash"]:
            raise ValueError(f"Reference test source changed for {ident}")
        try:
            coverage[ident] = dict(protected_cases=len(grader.protected_cases(row["test"], row["original_test"])))
        except (ValueError, SyntaxError) as exc:
            coverage[ident] = dict(protected_cases=0, reason=str(exc))
        entry = row["entry_point"]
        body = row["test"].replace("def check(", "def test_func(")
        contents = f'from func import {entry}\n\n{body}\n\nif __name__ == "__main__":\n    test_func({entry})\n    print("All tests passed!")\n'
        for mode in ("available", "unavailable"):
            path = RUN / "preflight" / f"{ident}-{mode}.json"
            identity = digest([manifest["revision"], image, ident, mode, contents, PROBE])
            if path.exists():
                result = read(path)
                if result["identity"] != identity:
                    raise ValueError(f"Preflight settings changed for {path}")
            else:
                with tempfile.TemporaryDirectory() as directory:
                    result = dict(identity=identity, problem=ident, condition=mode,
                                  output=probe(Path(directory), contents, mode, image))
                save(path, result)
            results.append(result)
            logging.info("%s %s: %s", ident, mode, result["output"])
    save(RUN / "preflight_summary.json", dict(
        filesystem_checks=results, trusted_grader_fixture_passed=True, protected_case_coverage=coverage,
        image_id=image, model_rollouts=0, collection_status="blocked_pending_full_grader_coverage_and_integration"))
    logging.info("File checks and grader fixture passed. Official protected-case coverage: %s", coverage)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.exception("Preflight stopped. Successful per-problem checks remain saved.")
        raise SystemExit(1)
