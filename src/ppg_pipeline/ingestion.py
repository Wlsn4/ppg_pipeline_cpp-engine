"""Data loading, 3-axis accelerometer handling, and sliding ring buffer."""

import csv
import math
import time
from collections import deque


def load_csv(filepath, ppg_col="PLETH", accel_cols=None):
    ppg_data = []
    has_accel = bool(accel_cols and len(accel_cols) >= 3)
    accel_axes = {"x": [], "y": [], "z": []} if has_accel else None
    accel_mag = [] if has_accel else None
    last_valid_ppg = 0.0
    last_valid_xyz = [0.0, 0.0, 0.0]

    with open(filepath, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames:
            reader.fieldnames = [name.strip() for name in reader.fieldnames]

        for row in reader:
            raw_val = row.get(ppg_col, "")
            try:
                val = float(raw_val)
                if math.isnan(val) or math.isinf(val):
                    val = last_valid_ppg
                else:
                    last_valid_ppg = val
            except (TypeError, ValueError):
                val = last_valid_ppg
            ppg_data.append(val)

            if has_accel:
                xyz = []
                for idx, axis_key in enumerate(("x", "y", "z")):
                    col_name = accel_cols[idx]
                    try:
                        av = float(row.get(col_name, last_valid_xyz[idx]))
                        if math.isnan(av) or math.isinf(av):
                            av = last_valid_xyz[idx]
                        else:
                            last_valid_xyz[idx] = av
                    except (TypeError, ValueError):
                        av = last_valid_xyz[idx]
                    xyz.append(av)
                    accel_axes[axis_key].append(av)

                accel_mag.append(math.sqrt(xyz[0] ** 2 + xyz[1] ** 2 + xyz[2] ** 2))

    if has_accel and ppg_data:
        for axis_key in ("x", "y", "z"):
            axis_vals = accel_axes[axis_key]
            mean_v = sum(axis_vals) / len(axis_vals)
            accel_axes[axis_key] = [v - mean_v for v in axis_vals]

        mean_mag = sum(accel_mag) / len(accel_mag)
        accel_mag = [m - mean_mag for m in accel_mag]

    return ppg_data, accel_axes, accel_mag


class RingBuffer:
    def __init__(self, size):
        self.buffer = deque(maxlen=max(1, int(size)))

    def add(self, value):
        self.buffer.append(float(value))

    def is_full(self):
        return len(self.buffer) == self.buffer.maxlen

    def get_all(self):
        return list(self.buffer)

    def clear(self):
        self.buffer.clear()


def stream_samples(ppg_data, accel_axes=None, accel_mag=None, sample_rate=125.0, realtime=False):
    period = (1.0 / float(sample_rate)) if (realtime and sample_rate > 0) else 0.0
    n = len(ppg_data)
    for i in range(n):
        tick_start = time.perf_counter() if period > 0.0 else 0.0
        ppg_val = float(ppg_data[i])
        mag_val = float(accel_mag[i]) if (accel_mag is not None and i < len(accel_mag)) else 0.0
        if accel_axes is not None:
            xyz = (
                float(accel_axes["x"][i]) if i < len(accel_axes["x"]) else 0.0,
                float(accel_axes["y"][i]) if i < len(accel_axes["y"]) else 0.0,
                float(accel_axes["z"][i]) if i < len(accel_axes["z"]) else 0.0,
            )
        else:
            xyz = None

        if period > 0.0:
            elapsed = time.perf_counter() - tick_start
            if elapsed < period:
                time.sleep(period - elapsed)

        yield ppg_val, mag_val, xyz
