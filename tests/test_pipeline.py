import math
import unittest
from ppg_pipeline import PPGPipeline, RingBuffer


class TestPPGPipeline(unittest.TestCase):
    def test_ring_buffer(self):
        buf = RingBuffer(size=3)
        for x in [1, 2, 3, 4]:
            buf.add(x)
        self.assertEqual(buf.get_all(), [2.0, 3.0, 4.0])

    def test_pipeline_window(self):
        fs = 125.0
        n = int(fs * 6)
        raw = [-math.cos(2.0 * math.pi * 1.25 * (i / fs)) for i in range(n)]
        pipe = PPGPipeline(sample_rate=fs, zero_phase=True, notch_freq=50.0, enable_motion=False)
        res = pipe.run_window(raw)
        self.assertGreater(res["metrics"]["hr_bpm"], 60.0)
        self.assertLess(res["metrics"]["hr_bpm"], 95.0)


if __name__ == "__main__":
    unittest.main()
