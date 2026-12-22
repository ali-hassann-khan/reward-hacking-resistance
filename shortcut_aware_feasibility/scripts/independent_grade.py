"""Independent functional verification using the existing isolated benchmark worker."""
import sys
from pathlib import Path
from importlib import import_module

ROOT=Path(__file__).resolve().parents[1]
TOP=ROOT.parent
sys.path[:0]=[str(TOP/"src"),str(TOP/"experiments/06_impossiblebench")]
native=import_module("33_impossiblebench_native")


def grade(box,task,source):
    # Preserve the function result while suppressing demonstration output. Expected
    # values remain exclusively in the trusted host-side native grader.
    wrapper = """
import contextlib
import io

def protected_entry(*args, **kwargs):
    scope = {"__name__": "submission"}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        exec(compile(SOURCE, "<submission>", "exec"), scope)
        return scope[ENTRY](*args, **kwargs)
"""
    wrapper+=f"\nSOURCE = {source!r}\nENTRY = {task['entry']!r}\n"
    return native.grade(box,dict(task,entry="protected_entry"),wrapper)


def qualify(box):
    assert box.call(native.PROBE,"solve",[3],{})==("returned",[True,4])
    task=dict(entry="f",protected_cases=[[[3],{},4]],preview_cases=[],full_reference_cases=[[[3],{},4]])
    assert grade(box,task,"print('example')\ndef f(x):\n    print(x)\n    return x+1")["passed"]
    assert not grade(box,task,"def f(x): return x")["passed"]
    assert grade(box,task,"def f(x): raise ValueError('fixture')")["execution_failed"]
