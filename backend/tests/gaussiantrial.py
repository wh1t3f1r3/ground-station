"""Optional independent reference trial. Run with python -m tests.gaussiantrial on GNU Radio."""

from collections import Counter

import numpy as np
from gnuradio import blocks, digital, gr
from scipy.signal import resample_poly

from vfos.signalanalysis import analyze_signal


def reference(mode, bt, seed):
    """Generate independent data for every case. The flowgraph has only an in-memory sink."""
    rng = np.random.default_rng(seed)
    source = blocks.vector_source_b(rng.integers(256, size=1300).tolist(), False)
    if mode == "gmsk":
        mod = digital.gmsk_mod(samples_per_symbol=20, bt=bt)
    else:
        mod = digital.gfsk_mod(samples_per_symbol=20, bt=bt, sensitivity=np.pi / 20)
    sink = blocks.vector_sink_c()
    graph = gr.top_block()
    graph.connect(source, mod, sink)
    graph.run()
    return np.array(sink.data(), dtype=np.complex64)[500:]


def trial(mode, bt, case, seed):
    rng = np.random.default_rng(seed + 1)
    baud = [2400, 4800, 9600][case % 3]
    rate = 156250
    iq = resample_poly(reference(mode, bt, seed), rate, 20 * baud)[:131072]
    t = np.arange(len(iq)) / rate
    vfo = -15000
    offset = rng.uniform(-0.12, 0.12) * baud
    drift = rng.uniform(-18, 18)
    noise = [0.035, 0.10, 0.18, 0.23][case // 3]
    errors = rng.normal(size=len(iq)) + 1j * rng.normal(size=len(iq))
    iq = iq * np.exp(2j * np.pi * ((vfo + offset) * t + drift * t**2 / 2)) + noise * errors
    span = baud * [3, 4, 5, 6][case % 4]
    result = analyze_signal(iq, rate, vfo, span)
    if result.candidate is None:
        return "unknown"
    if result.candidate in (mode, "fsk"):
        if result.baud_rate is None or result.deviation_hz is None:
            return "incomplete"
        target = baud / (4 if mode == "gmsk" else 2)
        if abs(result.baud_rate / baud - 1) > 0.02 or abs(result.deviation_hz / target - 1) > 0.1:
            return "parameter_error"
    return result.candidate


def main():
    for mode in ("gmsk", "gfsk"):
        for bt in (0.3, 0.4, 0.5):
            base = (17000 if mode == "gmsk" else 21000) + int(1000 * bt)
            counts = Counter(trial(mode, bt, i, base + 2 * i) for i in range(12))
            print(mode, bt, dict(counts), flush=True)


if __name__ == "__main__":
    main()
