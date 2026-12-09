"""ppg_pipeline: Zero-dependency PPG signal processing library."""

from . import config
from .derivatives import (
    central_difference,
    compute_derivatives,
    find_apg_landmarks,
    find_vpg_zero_crossings,
    savgol_smooth_5pt,
)
from .ingestion import RingBuffer, load_csv, stream_samples
from .metrics import compute_metrics, detect_peaks, estimate_spo2, filter_ibi_outliers
from .motion_mitigation import MultiAxisNLMS, NLMSFilter, assess_sqi, compute_kurtosis
from .pipeline import HAS_CPP_ENGINE, PPGPipeline
from .prefiltering import BiquadFilter, PPGPreFilter, compute_skewness

__version__ = "0.1.0"
__all__ = [
    "config",
    "RingBuffer",
    "load_csv",
    "stream_samples",
    "BiquadFilter",
    "PPGPreFilter",
    "compute_skewness",
    "NLMSFilter",
    "MultiAxisNLMS",
    "compute_kurtosis",
    "assess_sqi",
    "savgol_smooth_5pt",
    "central_difference",
    "find_vpg_zero_crossings",
    "find_apg_landmarks",
    "compute_derivatives",
    "detect_peaks",
    "filter_ibi_outliers",
    "estimate_spo2",
    "compute_metrics",
    "PPGPipeline",
    "HAS_CPP_ENGINE",
]
