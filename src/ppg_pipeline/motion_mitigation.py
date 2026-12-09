import math
from .config import (
    ACCEL_RMS_THRESHOLD,
    KURTOSIS_THRESHOLD,
    NLMS_EPS,
    NLMS_STEP_SIZE,
    NLMS_TAPS,
    SKEWNESS_MIN_THRESHOLD,
)
from .prefiltering import compute_skewness


class NLMSFilter:
    def __init__(self, taps=NLMS_TAPS, step_size=NLMS_STEP_SIZE, eps=NLMS_EPS):
        self.taps = max(1, int(taps))
        self.mu = float(step_size)
        self.eps = float(eps)
        self.w = [0.0] * self.taps
        self.buf = [0.0] * self.taps
        self.idx = 0

    def reset(self):
        self.w = [0.0] * self.taps
        self.buf = [0.0] * self.taps
        self.idx = 0

    def process_sample(self, d, x):
        self.buf[self.idx] = float(x)
        y_hat = 0.0
        power = self.eps

        for k in range(self.taps):
            b_idx = (self.idx - k) % self.taps
            xk = self.buf[b_idx]
            y_hat += self.w[k] * xk
            power += xk * xk

        err = float(d) - y_hat
        gain = (self.mu / power) * err

        for k in range(self.taps):
            b_idx = (self.idx - k) % self.taps
            self.w[k] += gain * self.buf[b_idx]

        self.idx = (self.idx + 1) % self.taps
        return err

    def process_window(self, ppg_window, motion_ref):
        if motion_ref is None or len(motion_ref) != len(ppg_window):
            return list(ppg_window)
        return [self.process_sample(d, x) for d, x in zip(ppg_window, motion_ref)]


class MultiAxisNLMS:
    def __init__(self, taps=NLMS_TAPS, step_size=NLMS_STEP_SIZE, eps=NLMS_EPS):
        self.taps = max(1, int(taps))
        self.mu = float(step_size)
        self.eps = float(eps)
        self.wx = [0.0] * self.taps
        self.wy = [0.0] * self.taps
        self.wz = [0.0] * self.taps
        self.bx = [0.0] * self.taps
        self.by = [0.0] * self.taps
        self.bz = [0.0] * self.taps
        self.idx = 0

    def reset(self):
        self.wx = [0.0] * self.taps
        self.wy = [0.0] * self.taps
        self.wz = [0.0] * self.taps
        self.bx = [0.0] * self.taps
        self.by = [0.0] * self.taps
        self.bz = [0.0] * self.taps
        self.idx = 0

    def process_sample(self, ppg_val, ax, ay, az):
        self.bx[self.idx] = float(ax)
        self.by[self.idx] = float(ay)
        self.bz[self.idx] = float(az)

        noise_est = 0.0
        power = self.eps

        for k in range(self.taps):
            b_idx = (self.idx - k) % self.taps
            xk = self.bx[b_idx]
            yk = self.by[b_idx]
            zk = self.bz[b_idx]
            noise_est += self.wx[k] * xk + self.wy[k] * yk + self.wz[k] * zk
            power += xk * xk + yk * yk + zk * zk

        err = float(ppg_val) - noise_est
        gain = (self.mu / power) * err

        for k in range(self.taps):
            b_idx = (self.idx - k) % self.taps
            self.wx[k] += gain * self.bx[b_idx]
            self.wy[k] += gain * self.by[b_idx]
            self.wz[k] += gain * self.bz[b_idx]

        self.idx = (self.idx + 1) % self.taps
        return err

    def process_window(self, ppg_window, ax_list, ay_list, az_list):
        n = len(ppg_window)
        if not (len(ax_list) == n and len(ay_list) == n and len(az_list) == n):
            return list(ppg_window)
        return [
            self.process_sample(p, x, y, z)
            for p, x, y, z in zip(ppg_window, ax_list, ay_list, az_list)
        ]


def compute_kurtosis(samples):
    n = len(samples)
    if n < 4:
        return 0.0
    mean_val = sum(samples) / n
    m2 = 0.0
    m4 = 0.0
    for v in samples:
        d = v - mean_val
        d2 = d * d
        m2 += d2
        m4 += d2 * d2
    variance = m2 / n
    if variance <= 1e-12:
        return 0.0
    return (m4 / n) / (variance * variance)


def assess_sqi(signal, motion_ref=None, accel_axes=None):
    n = len(signal)
    if n == 0:
        return {"ok": False, "reason": "empty_signal"}

    mean_val = sum(signal) / n
    rms = math.sqrt(sum((v - mean_val) ** 2 for v in signal) / n)
    if rms <= 1e-9:
        return {"ok": False, "reason": "flatline"}

    if accel_axes is not None and all(k in accel_axes for k in ("x", "y", "z")):
        m = len(accel_axes["x"])
        if m > 0:
            acc_rms = math.sqrt(
                sum(
                    accel_axes["x"][i] ** 2 + accel_axes["y"][i] ** 2 + accel_axes["z"][i] ** 2
                    for i in range(m)
                )
                / m
            )
            if acc_rms > ACCEL_RMS_THRESHOLD:
                return {"ok": False, "reason": "high_motion"}
    elif motion_ref is not None and len(motion_ref) > 0:
        acc_rms = math.sqrt(sum(float(v) ** 2 for v in motion_ref) / len(motion_ref))
        if acc_rms > ACCEL_RMS_THRESHOLD:
            return {"ok": False, "reason": "high_motion"}

    kurt = compute_kurtosis(signal)
    if kurt > KURTOSIS_THRESHOLD:
        return {"ok": False, "reason": "impulsive_artifact"}

    skew = compute_skewness(signal)
    if skew < SKEWNESS_MIN_THRESHOLD:
        return {"ok": False, "reason": "distorted_shape"}

    return {"ok": True, "reason": "ok"}
