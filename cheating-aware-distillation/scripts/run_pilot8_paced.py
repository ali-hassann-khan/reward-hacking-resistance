"""Resume the unchanged pilot with adaptive per-token thermal pacing."""

import hashlib
from pathlib import Path
import time

import run_pilot8 as pilot
from run_pilot8_supervised import temperature

STOP_C = 80
RESUME_C = 69
TARGET_C = 72


class PacedThermalWatch(pilot.ThermalWatch):
    def __init__(self):
        self.delay = 0.12
        super().__init__()

    def query(self):
        reading = temperature()
        if reading >= STOP_C:
            print(f"Cooling at {reading} C to {RESUME_C} C with the active prefix", flush=True)
            deadline = time.monotonic() + 300
            while reading > RESUME_C:
                if time.monotonic() > deadline:
                    raise RuntimeError(f"GPU could not cool to {RESUME_C} C within 300 seconds: {reading} C")
                time.sleep(3)
                reading = temperature()
            self.delay = max(0.20, self.delay)
        self.delay = min(0.65, max(0.055, self.delay + 0.009 * (reading - TARGET_C)))
        self.last = time.monotonic()

    def __call__(self, input_ids, scores, **kwargs):
        if time.monotonic() - self.last >= 2:
            self.query()
        time.sleep(self.delay)
        return False


if __name__ == "__main__":
    path = Path(__file__).resolve()
    pilot.RUN.mkdir(parents=True, exist_ok=True)
    pilot.write(pilot.RUN / "thermal_runtime_paced.json", dict(
        stop_c=STOP_C, resume_c=RESUME_C, target_c=TARGET_C, generation_probe_interval_seconds=2,
        per_token_delay_seconds=[0.055, 0.65],
        supervisor_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    ))
    pilot.ThermalWatch = PacedThermalWatch
    pilot.main()
