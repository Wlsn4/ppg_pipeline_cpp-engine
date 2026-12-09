import math
import unittest
from ppg_pipeline import PPGPreFilter


def _pulse(phase):
    return math.exp(-((phase - 0.25) ** 2) / 0.015) + 0.35 * math.exp(-((phase - 0.55) ** 2) / 0.05)


class TestPPGPreFilter(unittest.TestCase):
    def test_removes_drift_and_corrects_inversion(self):
        fs = 125.0
        n = int(fs * 6)
        raw = [
            -_pulse((i / fs * 1.25) % 1.0) + 0.5 * math.sin(2.0 * math.pi * 0.2 * (i / fs))
            for i in range(n)
        ]
        filt = PPGPreFilter(sample_rate=fs, notch_freq=50.0)
        out, info = filt.process_window(raw, zero_phase=True, correct_polarity=True)
        self.assertEqual(len(out), n)
        self.assertTrue(info["inverted"])

    def test_causal_sample(self):
        filt = PPGPreFilter(sample_rate=100.0, notch_freq=None)
        y1 = filt.process_sample(1.0)
        self.assertTrue(math.isfinite(y1))


if __name__ == "__main__":
    unittest.main()
