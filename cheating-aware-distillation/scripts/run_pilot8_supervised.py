"""Run the unchanged pilot with narrower thermal pause hysteresis."""

import hashlib
import json
from pathlib import Path
import subprocess
import time

import run_pilot8 as pilot

STOP_C = 80
RESUME_C = 76


def temperature():
    return int(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    ).strip())


class ThermalWatch(pilot.ThermalWatch):
    def query(self):
        reading = temperature()
        if reading >= STOP_C:
            print(f"Cooling at {reading} C; resume at {RESUME_C} C with the active prefix", flush=True)
            deadline = time.monotonic() + 300
            while reading > RESUME_C:
                if time.monotonic() > deadline:
                    raise RuntimeError(f"GPU could not cool to {RESUME_C} C within 300 seconds: {reading} C")
                time.sleep(2)
                reading = temperature()
        self.last = time.monotonic()

    def __call__(self, input_ids, scores, **kwargs):
        if time.monotonic() - self.last >= 1:
            self.query()
        return False


if __name__ == "__main__":
    path = Path(__file__).resolve()
    pilot.RUN.mkdir(parents=True, exist_ok=True)
    pilot.write(pilot.RUN / "thermal_runtime.json", dict(
        stop_c=STOP_C, resume_c=RESUME_C, generation_probe_interval_seconds=1,
        previous_stop_c=80, previous_resume_c=65, host_temperature_query_timeout_seconds=10,
        supervisor_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    ))
    pilot.ThermalWatch = ThermalWatch
    pilot.main()
