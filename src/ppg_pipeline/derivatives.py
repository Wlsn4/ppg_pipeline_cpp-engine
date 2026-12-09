"""Stage 3 derivatives: 5-point Savitzky-Golay smoothing, VPG, APG, and a/b landmarks."""


def savgol_smooth_5pt(samples):
    n = len(samples)
    if n < 5:
        return [float(v) for v in samples]

    out = [0.0] * n
    out[0] = float(samples[0])
    out[1] = float(samples[1])
    out[-2] = float(samples[-2])
    out[-1] = float(samples[-1])

    for i in range(2, n - 2):
        out[i] = (
            -3.0 * float(samples[i - 2])
            + 12.0 * float(samples[i - 1])
            + 17.0 * float(samples[i])
            + 12.0 * float(samples[i + 1])
            - 3.0 * float(samples[i + 2])
        ) / 35.0
    return out


def central_difference(samples, sample_rate):
    n = len(samples)
    fs = float(sample_rate)
    if n < 3 or fs <= 0.0:
        return [0.0] * n

    deriv = [0.0] * n
    deriv[0] = (float(samples[1]) - float(samples[0])) * fs
    for i in range(1, n - 1):
        deriv[i] = (float(samples[i + 1]) - float(samples[i - 1])) * 0.5 * fs
    deriv[-1] = (float(samples[-1]) - float(samples[-2])) * fs
    return deriv


def find_vpg_zero_crossings(vpg):
    crossings = []
    for i in range(len(vpg) - 1):
        if vpg[i] > 0.0 and vpg[i + 1] <= 0.0:
            crossings.append(i if abs(vpg[i]) <= abs(vpg[i + 1]) else i + 1)
    return crossings


def find_apg_landmarks(apg, peaks, sample_rate=125.0):
    landmarks = []
    n = len(apg)
    if n == 0:
        return landmarks

    lookback = max(2, int(round(0.25 * float(sample_rate))))
    lookahead = max(2, int(round(0.15 * float(sample_rate))))

    for p in peaks:
        start_a = max(0, p - lookback)
        end_a = min(n, p + 1)
        if end_a <= start_a:
            continue
        a_idx = max(range(start_a, end_a), key=lambda idx: apg[idx])

        start_b = a_idx
        end_b = min(n, a_idx + lookahead + 1)
        b_idx = min(range(start_b, end_b), key=lambda idx: apg[idx]) if end_b > start_b else a_idx

        landmarks.append({"peak": p, "a_idx": a_idx, "b_idx": b_idx})

    return landmarks


def compute_derivatives(signal, sample_rate=125.0, peaks=None):
    smoothed = savgol_smooth_5pt(signal)
    vpg = central_difference(smoothed, sample_rate)
    apg = central_difference(vpg, sample_rate)
    zero_crossings = find_vpg_zero_crossings(vpg)
    apg_landmarks = find_apg_landmarks(apg, peaks or [], sample_rate=sample_rate)

    return {
        "smoothed": smoothed,
        "vpg": vpg,
        "apg": apg,
        "vpg_zero_crossings": zero_crossings,
        "apg_landmarks": apg_landmarks,
    }
