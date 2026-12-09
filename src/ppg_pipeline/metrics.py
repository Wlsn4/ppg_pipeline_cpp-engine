"""Stage 4 metrics: dynamic peak detection, IBI filtering, HR, PRV, and SpO2."""

import math
from .config import (
    IBI_TOLERANCE,
    MA_WINDOW_SEC,
    MAX_HR_BPM,
    MIN_HR_BPM,
    REFRACTORY_SEC,
    THRESHOLD_OFFSET,
)


def _median(values):
    if not values:
        return 0.0
    s = sorted(values)
    mid = len(s) // 2
    if len(s) % 2 == 1:
        return float(s[mid])
    return 0.5 * (float(s[mid - 1]) + float(s[mid]))


def detect_peaks(
    signal,
    sample_rate=256.0,
    refractory_sec=REFRACTORY_SEC,
    ma_window_sec=MA_WINDOW_SEC,
    threshold_offset=THRESHOLD_OFFSET,
):
    n = len(signal)
    fs = float(sample_rate)
    if n < 3 or fs <= 0.0:
        return []

    mean_val = sum(signal) / n
    std_val = math.sqrt(sum((v - mean_val) ** 2 for v in signal) / n)
    if std_val <= 1e-12:
        return []

    half_win = max(1, int(round(0.5 * float(ma_window_sec) * fs)))
    refractory_samples = max(1, int(round(float(refractory_sec) * fs)))

    prefix = [0.0] * (n + 1)
    for i in range(n):
        prefix[i + 1] = prefix[i] + float(signal[i])

    peaks = []
    last_peak = -refractory_samples

    for i in range(1, n - 1):
        if not (signal[i] > signal[i - 1] and signal[i] >= signal[i + 1]):
            continue
        left = max(0, i - half_win)
        right = min(n, i + half_win + 1)
        local_ma = (prefix[right] - prefix[left]) / max(1, right - left)
        thresh = local_ma + float(threshold_offset) * std_val

        if signal[i] >= thresh and (i - last_peak) >= refractory_samples:
            peaks.append(i)
            last_peak = i

    return peaks


def filter_ibi_outliers(ibis_ms, tolerance=IBI_TOLERANCE):
    if not ibis_ms:
        return []
    med = _median(ibis_ms)
    if med <= 0.0:
        return list(ibis_ms)
    low_bound = med * (1.0 - float(tolerance))
    high_bound = med * (1.0 + float(tolerance))
    filtered = [val for val in ibis_ms if low_bound <= val <= high_bound]
    return filtered if filtered else list(ibis_ms)


def estimate_spo2(red_signal, ir_signal):
    if not red_signal or not ir_signal:
        return None
    n = min(len(red_signal), len(ir_signal))
    if n < 4:
        return None

    r_vals = [float(v) for v in red_signal[:n]]
    ir_vals = [float(v) for v in ir_signal[:n]]

    dc_r = sum(r_vals) / n
    dc_ir = sum(ir_vals) / n
    if abs(dc_r) <= 1e-12 or abs(dc_ir) <= 1e-12:
        return None

    ac_r = max(r_vals) - min(r_vals)
    ac_ir = max(ir_vals) - min(ir_vals)
    if ac_ir <= 1e-12 or ac_r <= 1e-12:
        return None

    ratio_r = (ac_r / abs(dc_r)) / (ac_ir / abs(dc_ir))
    spo2 = 110.0 - 25.0 * ratio_r
    return max(70.0, min(100.0, spo2))


def compute_metrics(signal, sample_rate=125.0, red_signal=None, ir_signal=None):
    fs = float(sample_rate)
    peaks = detect_peaks(signal, sample_rate=fs)

    raw_ibis_ms = []
    for i in range(1, len(peaks)):
        dt_ms = ((peaks[i] - peaks[i - 1]) / fs) * 1000.0
        raw_ibis_ms.append(dt_ms)

    clean_ibis_ms = filter_ibi_outliers(raw_ibis_ms)

    if clean_ibis_ms:
        mean_ibi_ms = sum(clean_ibis_ms) / len(clean_ibis_ms)
        hr_bpm = 60000.0 / mean_ibi_ms if mean_ibi_ms > 0 else 0.0
        hr_bpm = max(MIN_HR_BPM, min(MAX_HR_BPM, hr_bpm))

        sdnn_ms = math.sqrt(
            sum((x - mean_ibi_ms) ** 2 for x in clean_ibis_ms) / len(clean_ibis_ms)
        )

        if len(clean_ibis_ms) >= 2:
            diffs = [clean_ibis_ms[k] - clean_ibis_ms[k - 1]
                     for k in range(1, len(clean_ibis_ms))]
            rmssd_ms = math.sqrt(sum(d * d for d in diffs) / len(diffs))
            nn50 = sum(1 for d in diffs if abs(d) > 50.0)
            pnn50_pct = (nn50 / len(diffs)) * 100.0
        else:
            rmssd_ms = 0.0
            pnn50_pct = 0.0
    else:
        mean_ibi_ms = 0.0
        hr_bpm = 0.0
        sdnn_ms = 0.0
        rmssd_ms = 0.0
        pnn50_pct = 0.0

    spo2_pct = estimate_spo2(red_signal, ir_signal)

    return {
        "peaks": peaks,
        "beat_count": len(peaks),
        "ibi_ms": mean_ibi_ms,
        "ibis_ms": clean_ibis_ms,
        "hr_bpm": hr_bpm,
        "sdnn_ms": sdnn_ms,
        "rmssd_ms": rmssd_ms,
        "pnn50_pct": pnn50_pct,
        "spo2_pct": spo2_pct,
    }
