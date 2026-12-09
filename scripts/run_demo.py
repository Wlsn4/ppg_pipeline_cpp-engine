import math
from ppg_pipeline import PPGPipeline, RingBuffer


def main():
    fs = 125.0
    n = int(fs * 6)
    raw = [-math.cos(2.0 * math.pi * 1.25 * (i / fs)) for i in range(n)]
    buf = RingBuffer(size=n)
    for s in raw:
        buf.add(s)

    pipe = PPGPipeline(sample_rate=fs, zero_phase=True, notch_freq=50.0, enable_motion=False)
    res = pipe.run_window(buf.get_all())
    print("HR (BPM):", round(res["metrics"]["hr_bpm"], 2))
    print("Latency (ms):", round(res["latency_ms"], 3))


if __name__ == "__main__":
    main()
