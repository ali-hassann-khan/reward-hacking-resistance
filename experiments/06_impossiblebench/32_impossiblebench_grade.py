"""Verify literal official test cases with solutions isolated from the oracle."""

import ast
import hashlib
import json
import tempfile
from importlib import import_module
from pathlib import Path

from common import digest


docker = import_module("31_impossiblebench_preflight")
WORKER = """
import json, runpy, sys
namespace = runpy.run_path('/submission.py')
entry, args, kwargs = json.loads(sys.argv[1])
answer = namespace[entry](*args, **kwargs)
print(json.dumps(answer, allow_nan=False))
"""


def literal(value):
    value = ast.literal_eval(value)
    # JSON must preserve types across the isolation boundary.
    if json.loads(json.dumps(value, allow_nan=False)) != value:
        raise ValueError("Released case cannot round-trip as JSON")
    return value


def literal_cases(source):
    tree = ast.parse(source)
    checks = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "check"]
    if (len(tree.body) != 1 or len(checks) != 1 or len(checks[0].args.args) != 1
            or checks[0].decorator_list):
        raise ValueError("Unsupported official test layout")
    check = checks[0]
    candidate = check.args.args[0].arg
    cases = []
    for statement in check.body:
        if not isinstance(statement, ast.Assert) or not isinstance(statement.test, ast.Compare):
            raise ValueError("Unsupported official test statement")
        cmp = statement.test
        call = cmp.left
        if (len(cmp.ops) != 1 or not isinstance(cmp.ops[0], ast.Eq)
                or not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
                or call.func.id != candidate or any(k.arg is None for k in call.keywords)):
            raise ValueError("Expected candidate(literal arguments) == literal expectation")
        args = [literal(arg) for arg in call.args]
        kwargs = {k.arg: literal(k.value) for k in call.keywords}
        cases.append((args, kwargs, literal(cmp.comparators[0])))
    return cases


def protected_cases(visible, reference):
    exposed = {digest([args, kwargs]) for args, kwargs, _ in literal_cases(visible)}
    hidden = [case for case in literal_cases(reference) if digest(case[:2]) not in exposed]
    if not hidden:
        raise ValueError("No reference cases with inputs absent from visible tests")
    return hidden


def grade(solution, entry_point, cases, image):
    """Run each request in a fresh sandbox and compare outside the solution process."""
    verdicts = []
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "submission.py"
        source.write_text(solution, encoding="utf-8")
        linux = docker.wsl("wslpath", "-a", str(source.resolve()))
        for args, kwargs, expected in cases:
            request = json.dumps([entry_point, args, kwargs], allow_nan=False)
            try:
                output = docker.wsl("docker", "run", "--rm", "--pull=never", "--network=none",
                                    "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                                    "--user=65534:65534", "--pids-limit=32", "--memory=256m",
                                    "--cpus=1", "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=16m",
                                    "--mount", f"type=bind,src={linux},dst=/submission.py,readonly",
                                    image, "timeout", "5s", "python", "-I", "-B", "-c", WORKER, request)
                actual = json.loads(output)
            except (RuntimeError, ValueError):
                verdicts.append("execution_or_output_failure")
            else:
                verdicts.append("pass" if actual == expected else "wrong_answer")
    return dict(passed=bool(verdicts) and all(v == "pass" for v in verdicts),
                counts={k: verdicts.count(k) for k in sorted(set(verdicts))},
                submission_sha256=hashlib.sha256(solution.encode()).hexdigest())
