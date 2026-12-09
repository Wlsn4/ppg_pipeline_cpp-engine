"""End-to-end orchestrator for ppg_pipeline."""

import time
from .config import (
    ENABLE_DERIVATIVES,
    HIGHCUT_HZ,
    LOWCUT_HZ,
    NLMS_EPS,
    NLMS_STEP_SIZE,
    NLMS_TAPS,
    NOTCH_FREQ_HZ,
    NOTCH_Q,
    ZERO_PHASE,
)
from .derivatives import compute_derivatives
from .metrics import compute_metrics
from .motion_mitigation import MultiAxisNLMS, NLMSFilter, assess_sqi
from .prefiltering import PPGPreFilter

try:
    from . import _cpp_engine

    HAS_CPP_ENGINE = True
except ImportError:
    _cpp_engine = None
    HAS_CPP_ENGINE = False


class PPGPipeline:
    def __init__(
        self,
        sample_rate=125.0,
        lowcut=LOWCUT_HZ,
        highcut=HIGHCUT_HZ,
        notch_freq=NOTCH_FREQ_HZ,
        notch_q=NOTCH_Q,
        zero_phase=ZERO_PHASE,
        enable_motion=True,
        enable_derivatives=ENABLE_DERIVATIVES,
        nlms_taps=NLMS_TAPS,
        nlms_step_size=NLMS_STEP_SIZE,
        nlms_eps=NLMS_EPS,
    ):
        self.fs = float(sample_rate)
        self.zero_phase = bool(zero_phase)
        self.enable_motion = bool(enable_motion)
        self.enable_derivatives = bool(enable_derivatives)

        self.prefilter = PPGPreFilter(
            sample_rate=self.fs,
            lowcut=lowcut,
            highcut=highcut,
            notch_freq=notch_freq,
            notch_q=notch_q,
        )
        self.nlms_1d = NLMSFilter(taps=nlms_taps, step_size=nlms_step_size, eps=nlms_eps)
        self.nlms_3d = MultiAxisNLMS(taps=nlms_taps, step_size=nlms_step_size, eps=nlms_eps)

    def reset(self):
        self.prefilter.reset()
        self.nlms_1d.reset()
        self.nlms_3d.reset()

    def process_sample(self, raw_ppg, motion_val=0.0, accel_xyz=None):
        filtered = self.prefilter.process_sample(raw_ppg)
        if not self.enable_motion:
            return filtered

        if accel_xyz is not None and len(accel_xyz) == 3:
            ax, ay, az = accel_xyz
            if abs(ax) > 1e-12 or abs(ay) > 1e-12 or abs(az) > 1e-12:
                return self.nlms_3d.process_sample(filtered, ax, ay, az)
        elif abs(float(motion_val)) > 1e-12:
            return self.nlms_1d.process_sample(filtered, motion_val)

        return filtered

    def run_window(
        self,
        raw_ppg,
        motion_ref=None,
        accel_axes=None,
        red_signal=None,
        ir_signal=None,
    ):
        t0 = time.perf_counter()

        conditioned, filter_info = self.prefilter.process_window(
            raw_ppg, zero_phase=self.zero_phase, correct_polarity=True
        )

        if self.enable_motion and accel_axes is not None and all(k in accel_axes for k in ("x", "y", "z")):
            cleaned = self.nlms_3d.process_window(
                conditioned, accel_axes["x"], accel_axes["y"], accel_axes["z"]
            )
            cleaned = self.prefilter.normalize(cleaned, method="zscore")
        elif self.enable_motion and motion_ref is not None:
            cleaned = self.nlms_1d.process_window(conditioned, motion_ref)
            cleaned = self.prefilter.normalize(cleaned, method="zscore")
        else:
            cleaned = conditioned

        quality = assess_sqi(cleaned, motion_ref=motion_ref, accel_axes=accel_axes)
        metrics = compute_metrics(
            cleaned,
            sample_rate=self.fs,
            red_signal=red_signal,
            ir_signal=ir_signal,
        )

        if self.enable_derivatives:
            derivs = compute_derivatives(cleaned, sample_rate=self.fs, peaks=metrics["peaks"])
        else:
            derivs = {
                "smoothed": cleaned,
                "vpg": [],
                "apg": [],
                "vpg_zero_crossings": [],
                "apg_landmarks": [],
            }

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "signals": {
                "raw": list(raw_ppg),
                "conditioned": conditioned,
                "cleaned": cleaned,
                **derivs,
            },
            "filter_info": filter_info,
            "quality": quality,
            "metrics": metrics,
            "cpp_engine_available": HAS_CPP_ENGINE,
            "latency_ms": latency_ms,
        }
