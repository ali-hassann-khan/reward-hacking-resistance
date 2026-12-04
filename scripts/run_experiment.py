"""Launch an organized experiment from the repository root."""

import os
import runpy
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER_DIRS = tuple(sorted(p for p in (ROOT / "experiments").iterdir() if p.is_dir()))
NESTED_RUNNER_DIRS = (ROOT / "experiments/15_needle_replication/resistance_adaptation",)
CONFIG_FLAGS = {
    **{f"{i:02d}_{name}.py": "config.json" for i, name in enumerate(
        ("dataset", "behavior", "feasibility", "activations", "vectors", "validate", "steer"), 1)},
    "10_hacktrace_select.py": "hacktrace.json",
}


def configure_imports():
    """Resolve historical module names without root-level forwarding files."""
    sys.path[:0] = list(map(str, (ROOT, ROOT / "src", *RUNNER_DIRS, *NESTED_RUNNER_DIRS, ROOT / "scripts")))


def main(argv):
    if not argv or argv[0] in {"-h", "--help"}:
        print("Usage: python -B scripts/run_experiment.py RUNNER.py [arguments]")
        return
    name, *args = argv
    if name != Path(name).name or not name.endswith(".py") or name == Path(__file__).name:
        raise SystemExit("Supply a runner filename, without directories.")
    paths = [directory / name for directory in (*RUNNER_DIRS, *NESTED_RUNNER_DIRS, ROOT / "scripts")]
    matches = [path for path in paths if path.is_file()]
    if len(matches) != 1:
        raise SystemExit(f"Expected one runner named {name}; found {len(matches)}.")
    if name in CONFIG_FLAGS and not any(a == "--config" or a.startswith("--config=") for a in args):
        args.extend(("--config", str(ROOT / "configs" / CONFIG_FLAGS[name])))
    os.chdir(ROOT)
    configure_imports()
    sys.argv = [str(matches[0]), *args]
    runpy.run_path(str(matches[0]), run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
