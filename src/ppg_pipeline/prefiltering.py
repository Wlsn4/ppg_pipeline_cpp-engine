"""Stage 1 pre-filtering: Butterworth biquads, notch, skewness polarity, normalisation."""

import math
from .config import (
    CORRECT_POLARITY,
    HIGHCUT_HZ,
    LOWCUT_HZ,
    NORMALIZE_METHOD,
    NOTCH_FREQ_HZ,
    NOTCH_Q,
    ZERO_PHASE,
)


class BiquadFilter:
    def __init__(self, b0=1.0, b1=0.0, b2=0.0, a1=0.0, a2=0.0):
        self.b0 = float(b0)
        self.b1 = float(b1)
        self.b2 = float(b2)
        self.a1 = float(a1)
        self.a2 = float(a2)
        self.z1 = 0.0
        self.z2 = 0.0

    def reset(self):
        self.z1 = 0.0
        self.z2 = 0.0

    def process_sample(self, x):
        x = float(x)
        y = self.b0 * x + self.z1
        self.z1 = self.b1 * x - self.a1 * y + self.z2
        self.z2 = self.b2 * x - self.a2 * y
        return y

    def process_block(self, samples):
        return [self.process_sample(s) for s in samples]


def _butterworth_2nd_order_highpass(fs, fc):
    if fc <= 0.0 or fc >= 0.5 * fs:
        return BiquadFilter(1.0, 0.0, 0.0, 0.0, 0.0)
    k = math.tan(math.pi * fc / fs)
    norm = 1.0 / (1.0 + math.sqrt(2.0) * k + k * k)
    return BiquadFilter(
        norm,
        -2.0 * norm,
        norm,
        2.0 * (k * k - 1.0) * norm,
        (1.0 - math.sqrt(2.0) * k + k * k) * norm,
    )


def _butterworth_2nd_order_lowpass(fs, fc):
    if fc <= 0.0 or fc >= 0.5 * fs:
        return BiquadFilter(1.0, 0.0, 0.0, 0.0, 0.0)
    k = math.tan(math.pi * fc / fs)
    norm = 1.0 / (1.0 + math.sqrt(2.0) * k + k * k)
    return BiquadFilter(
        k * k * norm,
        2.0 * k * k * norm,
        k * k * norm,
        2.0 * (k * k - 1.0) * norm,
        (1.0 - math.sqrt(2.0) * k + k * k) * norm,
    )


def _iir_notch(fs, f0, q=30.0):
    if f0 is None or f0 <= 0.0 or f0 >= 0.5 * fs:
        return None
    w0 = 2.0 * math.pi * f0 / fs
    alpha = math.sin(w0) / (2.0 * max(1e-6, float(q)))
    a0 = 1.0 + alpha
    return BiquadFilter(
        1.0 / a0,
        (-2.0 * math.cos(w0)) / a0,
        1.0 / a0,
        (-2.0 * math.cos(w0)) / a0,
        (1.0 - alpha) / a0,
    )


def compute_skewness(samples):
    n = len(samples)
    if n < 3:
        return 0.0
    mean_val = sum(samples) / n
    m2 = 0.0
    m3 = 0.0
    for v in samples:
        d = v - mean_val
        m2 += d * d
        m3 += d * d * d
    variance = m2 / n
    if variance <= 1e-12:
        return 0.0
    return (m3 / n) / (variance ** 1.5)


class PPGPreFilter:
    def __init__(
        self,
        sample_rate=125.0,
        lowcut=LOWCUT_HZ,
        highcut=HIGHCUT_HZ,
        notch_freq=NOTCH_FREQ_HZ,
        notch_q=NOTCH_Q,
    ):
        self.fs = float(sample_rate)
        self.lowcut = float(lowcut)
        self.highcut = float(highcut)
        self.notch_freq = notch_freq
        self.notch_q = float(notch_q)

        self.sections = [
            _butterworth_2nd_order_highpass(self.fs, self.lowcut),
            _butterworth_2nd_order_highpass(self.fs, self.lowcut),
            _butterworth_2nd_order_lowpass(self.fs, self.highcut),
            _butterworth_2nd_order_lowpass(self.fs, self.highcut),
        ]
        notch = _iir_notch(self.fs, self.notch_freq, self.notch_q)
        if notch is not None:
            self.sections.append(notch)

    def reset(self):
        for sec in self.sections:
            sec.reset()

    def process_sample(self, x):
        val = float(x)
        for sec in self.sections:
            val = sec.process_sample(val)
        return val

    def _run_forward(self, samples):
        out = [float(v) for v in samples]
        for sec in self.sections:
            sec.reset()
            out = sec.process_block(out)
        return out

    def normalize(self, samples, method=NORMALIZE_METHOD):
        n = len(samples)
        if n == 0:
            return []
        if method == "minmax":
            lo = min(samples)
            hi = max(samples)
            span = hi - lo
            if span <= 1e-12:
                return [0.0 for _ in samples]
            return [(v - lo) / span for v in samples]

        mean_val = sum(samples) / n
        var_val = sum((v - mean_val) ** 2 for v in samples) / n
        std_val = math.sqrt(var_val) if var_val > 1e-12 else 1.0
        return [(v - mean_val) / std_val for v in samples]

    def process_window(
        self,
        samples,
        zero_phase=ZERO_PHASE,
        correct_polarity=CORRECT_POLARITY,
        normalize_method=NORMALIZE_METHOD,
    ):
        if not samples:
            return [], {"inverted": False, "skewness": 0.0}

        if zero_phase and len(samples) > 6:
            fwd = self._run_forward(samples)
            rev = self._run_forward(list(reversed(fwd)))
            y = list(reversed(rev))
        else:
            y = [self.process_sample(v) for v in samples]

        skew = compute_skewness(y)
        inverted = False
        if correct_polarity and skew < 0.0:
            y = [-v for v in y]
            inverted = True
            skew = -skew

        normed = self.normalize(y, method=normalize_method) if normalize_method else y
        return normed, {"inverted": inverted, "skewness": skew}
