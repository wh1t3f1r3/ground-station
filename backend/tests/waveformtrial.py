"""Run a deterministic synthetic stress test with python -m tests.waveformtrial."""

from collections import Counter

import numpy as np

from tests.testwaveforms import RATE, VFO, N, _afsk, _bits, _fm, _fsk, _iq
from vfos.signalanalysis import analyze_signal

MODES = ("fsk", "msk", "gfsk", "gmsk", "qpsk", "oqpsk", "afsk", "nfm", "noise")
TIME = np.arange(N) / RATE


def trial(mode, case, seed):
    baud = (1200, 1800, 3600, 4800)[case % 4]
    span = min(30000, baud * (3, 4, 5, 6)[case // 6])
    if mode in ("fsk", "msk", "gfsk", "gmsk"):
        index = 0.5 if mode.endswith("msk") else 1
        sigma = {"gfsk": 0.15, "gmsk": 0.22}.get(mode, 0)
        wave = _fsk(baud, index, sigma, seed)
    elif mode in ("qpsk", "oqpsk"):
        delay = 0.5 if mode == "oqpsk" else 0
        wave = (_bits(baud, seed) + 1j * _bits(baud, seed + 101, delay)) / np.sqrt(2)
    elif mode == "afsk":
        wave, span = _afsk(1200, seed), 20000
    elif mode == "nfm":
        wave, span = _fm(2500 * np.sin(2 * np.pi * (410 + case * 109) * TIME)), 18000
    else:
        wave = np.zeros(N)
    # Offset, linear drift, receiver noise and channel width all vary.
    drift = (-17, 0, 12)[case % 3]
    iq = _iq(
        wave * np.exp(1j * np.pi * drift * TIME**2),
        offset=VFO + 19 * case - 91,
        noise=(0.05, 0.13, 0.24)[(case // 2) % 3],
        seed=seed,
    )
    result = analyze_signal(iq, RATE, VFO, span)
    return result.candidate or result.status


def main():
    for mode in MODES:
        counts = Counter(trial(mode, i, 1823 + i) for i in range(24))
        print(mode, dict(counts))


if __name__ == "__main__":
    main()
