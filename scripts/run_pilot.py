"""Run the existing synthetic pilot stages and tee their output on Windows."""

import msvcrt
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import monotonic


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "pilot"
STAGES = (("01_dataset.py", "--pilot"), ("02_behavior.py",), ("03_feasibility.py",))


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "pilot.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            print("ERROR: another pilot launcher holds the run lock.", file=sys.stderr)
            return 1
        with (RUN / "pilot.log").open("a", encoding="utf-8", buffering=1) as log:
            return run_stages(log)


def run_stages(log):
    started = monotonic()

    def emit(line):
        log.write(line + "\n")
        print(line, flush=True)

    emit(f"Pilot session started {datetime.now().astimezone().isoformat()}")
    stage = "startup"
    try:
        for stage, *flags in STAGES:
            emit(f"Starting {stage} (session elapsed {monotonic() - started:.1f}s)")
            command = [sys.executable, "-B", "-u", str(ROOT / "scripts" / "run_experiment.py"),
                       stage, *flags, "--run", str(RUN)]
            with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                                  env={**os.environ, "PYTHONIOENCODING": "utf-8"}) as child:
                try:
                    for line in child.stdout:
                        emit(line.rstrip("\r\n"))
                except BaseException:
                    child.terminate()
                    raise
                status = child.wait()
            if status:
                emit(f"ERROR: {stage} exited with code {status} after {monotonic() - started:.1f}s. "
                     "Rerun the launcher to resume.")
                return status
    except KeyboardInterrupt:
        emit(f"Interrupted during {stage} after {monotonic() - started:.1f}s. Rerun to resume.")
        return 130
    except OSError as exc:
        emit(f"ERROR during {stage} after {monotonic() - started:.1f}s: {exc}")
        return 1
    emit(f"Pilot complete in {monotonic() - started:.1f}s this session. Report: {RUN / 'feasibility.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
