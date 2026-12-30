"""Independent synthetic sources and lookalikes for the VFO analyzer."""

from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, hilbert, sosfilt

from vfos.signalanalysis import analyze_signal

RATE = 96000
VFO = 17500
N = 262144


def _iq(wave, rate=RATE, offset=VFO, noise=0.06, seed=58):
    rng = np.random.default_rng(seed)
    t = np.arange(len(wave)) / rate
    errors = rng.normal(size=len(t)) + 1j * rng.normal(size=len(t))
    return (wave * np.exp(2j * np.pi * offset * t) + noise * errors).astype(np.complex64)


def _fm(hz):
    return np.exp(2j * np.pi * np.cumsum(hz) / RATE)


def _bits(baud, seed, shift=0.0):
    index = (np.arange(N) * baud / RATE + shift).astype(int)
    return np.random.default_rng(seed).choice([-1.0, 1.0], index[-1] + 1)[index]


def _fsk(baud, index, sigma, seed):
    signs = _bits(baud, seed, 0.33)
    if sigma:
        signs = gaussian_filter1d(signs, sigma * RATE / baud)
    return _fm(baud * index / 2 * signs)


@pytest.mark.parametrize("baud", [1200, 2400, 4800])
@pytest.mark.parametrize(
    "index,sigma,expected", [(0.5, 0, "fsk"), (1, 0, "fsk"), (1, 0.15, "gfsk"), (0.5, 0.22, "gmsk")]
)
def test_frequency_pulse_shape(baud, index, sigma, expected):
    iq = _iq(_fsk(baud, index, sigma, 12), offset=VFO - 93)
    result = analyze_signal(iq, RATE, VFO, 6 * baud)
    assert result.candidate == expected
    assert result.baud_rate == pytest.approx(baud, rel=0.02)


@pytest.mark.parametrize("baud", [1200, 2400, 4800])
@pytest.mark.parametrize("staggered", [True, False])
def test_quadrature_timing(baud, staggered):
    wave = (_bits(baud, 81) + 1j * _bits(baud, 44, 0.5 if staggered else 0)) / np.sqrt(2)
    result = analyze_signal(_iq(wave, offset=VFO + 157), RATE, VFO, 6 * baud)
    assert result.candidate == ("oqpsk" if staggered else "qpsk")
    assert result.baud_rate == pytest.approx(baud, rel=0.02)


def _afsk(baud, seed=16):
    tone = 1700 + 500 * _bits(baud, seed, 0.25)
    return _fm(2500 * np.sin(2 * np.pi * np.cumsum(tone) / RATE))


def test_bell_tones_and_clock():
    result = analyze_signal(_iq(_afsk(1200)), RATE, VFO, 20000)
    assert result.candidate == "afsk"
    assert result.baud_rate == 1200


@pytest.mark.parametrize("baud,high", [(1200, 1800), (2400, 2400)])
def test_wrong_high_tone_is_not_bell_202(baud, high):
    tones = np.where(_bits(baud, 44) > 0, high, 1200)
    wave = _fm(2500 * np.sin(2 * np.pi * np.cumsum(tones) / RATE))
    assert analyze_signal(_iq(wave), RATE, VFO, 16000).candidate != "afsk"


def _four_level_audio(rate, baud, deviation, repeat=None):
    # Pulse-shape impulses at symbol instants with a root raised cosine.
    stride = rate // baud
    rng = np.random.default_rng(107)
    symbols = rng.choice([-3, -1, 1, 3], size=repeat or N // stride + 1)
    impulses = np.zeros(N)
    impulses[::stride] = np.resize(symbols, len(impulses[::stride])) * stride * deviation / 3
    normalized = np.fft.rfftfreq(N, 1 / rate) / baud
    transition = np.clip((normalized - 0.4) / 0.2, 0, 1)
    return np.fft.irfft(np.fft.rfft(impulses) * np.cos(np.pi / 2 * transition))


@pytest.mark.parametrize("repeat", [None, 8, 16])
def test_digital_clock_survives_filtering_and_repeating_payloads(repeat):
    wave = _fm(_four_level_audio(RATE, 4800, 1944, repeat))
    result = analyze_signal(_iq(wave), RATE, VFO, 16000)
    assert result.candidate is None
    assert result.digital_timing


@pytest.mark.parametrize("index", [0.35, 0.75, 1.5])
def test_rounded_gaussian_fsk_is_not_analog_voice(index):
    iq = _iq(_fsk(4800, index, 0.44, 413), noise=0.35)
    result = analyze_signal(iq, RATE, VFO, 16000)
    if index == 0.35:
        assert result.bandwidth_hz < 4800
    assert result.digital_timing
    assert result.candidate is None


def test_short_bell_packets_on_a_carrier_do_not_vote_for_voice():
    time = np.arange(N) / RATE
    tone = 1700 + 500 * _bits(1200, 331)
    audio = 2400 * np.sin(2 * np.pi * np.cumsum(tone) / RATE)
    wave = _fm(np.where(time % 0.15 < 0.08, audio, 0))
    assert analyze_signal(_iq(wave), RATE, VFO, 16000).candidate != "nfm"


@pytest.mark.parametrize("baud", [25000, 40000])
def test_fast_four_level_data_is_not_wide_fm(baud):
    rate = baud * 20
    audio = _four_level_audio(rate, baud, 20000)
    iq = _iq(np.exp(2j * np.pi * np.cumsum(audio) / rate), rate=rate, offset=80000)
    result = analyze_signal(iq, rate, 80000, 150000)
    assert result.candidate is None
    assert result.digital_timing


def test_simultaneous_bell_tones_and_wrong_rate():
    t = np.arange(N) / RATE
    pair = _fm(1300 * (np.cos(2 * np.pi * 1200 * t) + np.sin(2 * np.pi * 2200 * t)))
    for wave in (pair, _afsk(800), _afsk(600)):
        assert analyze_signal(_iq(wave), RATE, VFO, 20000).candidate != "afsk"


@pytest.mark.parametrize("sign", [-1, 1])
def test_sideband_requires_carrier_reference(sign):
    rng = np.random.default_rng(321)
    voice = sosfilt(
        butter(8, [400, 2650], fs=RATE, btype="bandpass", output="sos"), rng.normal(size=N)
    )
    wave = hilbert(voice)
    iq = _iq(wave if sign > 0 else wave.conj(), noise=0.01)
    assert analyze_signal(iq, RATE, VFO, 8000).sideband_hint is None
    result = analyze_signal(iq, RATE, VFO, 8000, vfo_is_carrier=True)
    assert result.sideband_hint == ("usb" if sign > 0 else "lsb")


def _chirps(sf, bw, reverse=True, noise=0.4):
    # Integrate a wrapped linear frequency ramp at four samples per chip.
    length = 4 * 2**sf
    phase = (np.arange(length) + 0.5) / length - 0.5
    up = np.exp(2j * np.pi * np.cumsum(phase) / 4)
    sync = [np.roll(up, length // 8), np.roll(up, length // 4)]
    tail = up.conj() if reverse else up
    preamble = np.concatenate([up] * 8 + sync + [tail, tail, tail[: length // 4]])
    samples = np.pad(preamble, (length // 3 + 33, max(1024, 65536 - len(preamble))))
    return _iq(samples, rate=bw * 4, offset=VFO + 197, noise=noise)


@pytest.mark.parametrize("sf,bw", [(7, 125000), (9, 250000), (12, 125000), (8, 62500)])
def test_chirp_preamble(sf, bw):
    result = analyze_signal(_chirps(sf, bw), 4 * bw, VFO, bw * 1.5)
    assert result.candidate == "lora"
    assert result.spreading_factor == sf
    assert result.chirp_bandwidth_hz == bw
    assert result.baud_rate == bw / 2**sf


def test_upchirps_alone_are_not_a_lora_preamble():
    iq = _chirps(8, 125000, False)
    assert analyze_signal(iq, 500000, VFO, 180000).candidate != "lora"


def test_weak_bpsk_requires_a_repeatable_clock():
    iq = _iq(_bits(1200, 14), noise=0.8)
    result = analyze_signal(iq, RATE, VFO, 4800)
    assert result.snr_db < 12
    assert result.candidate == "bpsk"
    assert result.baud_rate == pytest.approx(1200, abs=3)


def test_weak_chirp_preamble_below_the_peak_threshold():
    result = analyze_signal(_chirps(9, 125000, noise=3), 500000, VFO, 180000)
    assert result.peak_above_noise_db < 6
    assert result.candidate == "lora"
    assert result.spreading_factor == 9


def test_drifting_staggered_transitions_are_not_narrow_fm():
    t = np.arange(N) / RATE
    wave = (_bits(1200, 842) + 1j * _bits(1200, 943, 0.5)) / np.sqrt(2)
    result = analyze_signal(
        _iq(wave * np.exp(1j * np.pi * 12 * t**2), offset=VFO - 34, noise=0.05, seed=842),
        RATE,
        VFO,
        7200,
    )
    assert result.candidate == "oqpsk"
    assert result.baud_rate == pytest.approx(1200, abs=3)


def test_band_limited_msk_does_not_prove_gaussian_shaping():
    iq = _iq(_fsk(4800, 0.5, 0, 847), noise=0.24, seed=847)
    assert analyze_signal(iq, RATE, VFO, 14400).candidate == "fsk"


def test_double_sideband_energy_does_not_suggest_usb_or_lsb():
    wave = np.cos(2 * np.pi * 1000 * np.arange(N) / RATE)
    result = analyze_signal(_iq(wave), RATE, VFO, 8000, vfo_is_carrier=True)
    assert result.sideband_hint is None


@pytest.mark.parametrize(
    "name, rate, span, sf, bw, chip_rate",
    [
        ("kosar", 500000, 180000, 8, 125000, 125000),
        ("ufo", 31250, 15000, 12, 10400, 125000 / 12),
    ],
)
def test_recorded_preambles(name, rate, span, sf, bw, chip_rate):
    # Independently decoded references in tests/fixtures/lora/README.md.
    path = Path(__file__).parent / "fixtures" / "lora" / f"{name}.npz"
    with np.load(path) as fixture:
        iq = (fixture["iq"].astype(np.float32) * fixture["scale"]).view(np.complex64).ravel()
    result = analyze_signal(iq, rate, 0, span)
    assert result.candidate == "lora"
    assert result.spreading_factor == sf
    assert result.chirp_bandwidth_hz == bw
    assert result.baud_rate == pytest.approx(chip_rate / 2**sf)


@pytest.mark.parametrize("mode", ["bpsk", "qpsk", "oqpsk", "8psk"])
@pytest.mark.parametrize("rolloff", [0.25, 0.45, 0.65])
def test_filtered_constellations(mode, rolloff):
    # Build the transmit pulse in the frequency domain so the test does
    # not rely on transition detectors or a particular receiver filter.
    rng = np.random.default_rng(3467)
    period = 32
    baud = RATE / period
    order = {"bpsk": 2, "qpsk": 4, "oqpsk": 4, "8psk": 8}[mode]
    pulses = np.zeros(N, dtype=np.complex128)
    symbols = rng.integers(order, size=N // period)
    pulses[::period] = np.exp(1j * np.pi * (2 * symbols + 1) / order)
    if mode == "oqpsk":
        pulses.imag = np.roll(pulses.imag, period // 2)
    normalized = abs(np.fft.fftfreq(N)) * period
    transition = np.clip((normalized - (1 - rolloff) / 2) / rolloff, 0, 1)
    response = np.cos(np.pi / 2 * transition)
    wave = np.fft.ifft(np.fft.fft(pulses) * response) * period
    result = analyze_signal(_iq(wave, offset=VFO - 141), RATE, VFO, 4 * baud)
    if mode == "8psk":
        assert result.candidate is None
    else:
        assert result.candidate == mode
        assert result.baud_rate == pytest.approx(baud, rel=0.01)


@pytest.mark.parametrize("mode, index", [("gmsk", 0.5), ("gfsk", 1.0)])
@pytest.mark.parametrize("bt", [0.3, 0.4, 0.5])
def test_slow_gaussian_transitions_do_not_look_like_voice_fm(mode, index, bt):
    sigma = np.sqrt(np.log(2)) / (2 * np.pi * bt)
    wave = _fsk(4800, index, sigma, 481)
    result = analyze_signal(_iq(wave, offset=VFO + 230, noise=0.15), RATE, VFO, 24000)
    assert result.candidate == mode
    assert result.baud_rate == pytest.approx(4800, rel=0.01)
    assert result.deviation_hz == pytest.approx(2400 * index, rel=0.05)


@pytest.mark.parametrize("drift", [-40, 12])
def test_common_drift_preserves_the_gaussian_clock(drift):
    t = np.arange(N) / RATE
    wave = _fsk(1200, 0.5, 0.3, 102) * np.exp(1j * np.pi * drift * t * t)
    result = analyze_signal(_iq(wave, offset=VFO + 30, noise=0.1), RATE, VFO, 6000)
    assert result.candidate == "gmsk"
    assert result.baud_rate == pytest.approx(1200, abs=2)
    assert result.deviation_hz == pytest.approx(300, abs=2)


def test_beating_tones_do_not_supply_a_quadrature_clock():
    t = np.arange(N // 2) / RATE
    pair = np.exp(2j * np.pi * 2300 * t) + 0.5 * np.exp(-2j * np.pi * 1200 * t)
    result = analyze_signal(_iq(pair), RATE, VFO, 18000)
    assert result.candidate is None
    assert result.baud_rate is None


def test_four_frequency_states_are_not_narrowband_voice():
    levels = np.random.default_rng(718).choice([-3, -1, 1, 3], size=N // 32)
    wave = _fm(np.repeat(levels, 32) * 900)
    result = analyze_signal(_iq(wave), RATE, VFO, 18000)
    assert result.status == "detected"
    assert result.candidate is None


@pytest.mark.parametrize("baud", [1500, 2400, 3200, 4800])
@pytest.mark.parametrize("noise", [0.14, 0.25])
def test_smoothed_four_level_data_does_not_become_voice(baud, noise):
    samples = RATE // baud
    levels = np.random.default_rng(111).choice([-3, -1, 1, 3], N // samples + 1)
    shaped = gaussian_filter1d(np.repeat(levels, samples)[:N] * 900.0, 0.2 * samples)
    result = analyze_signal(_iq(_fm(shaped), noise=noise), RATE, VFO, 28000)
    assert result.status == "detected"
    assert result.candidate != "nfm"


def test_fast_four_level_clock_survives_one_symbol_difference_null():
    levels = np.random.default_rng(741).choice([-3, -1, 1, 3], N // 16)
    shaped = gaussian_filter1d(np.repeat(levels, 16) * 750.0, 0.24 * 16)
    iq = _iq(_fm(shaped), noise=0.32, seed=929)
    assert analyze_signal(iq, RATE, VFO, 28000).candidate is None


@pytest.mark.parametrize("middle", ["voiced", "weak", "dropout", "am", "fsk", "four"])
def test_fading_voice_requires_continuity_without_competing_modes(middle):
    # Changing harmonics and syllable levels on a carrier with amplitude fading.
    phase = 2 * np.pi * np.arange(N) / RATE
    pitch = 130 + 35 * np.sin(3 * phase)
    fundamental = 2 * np.pi * np.cumsum(pitch) / RATE
    audio = (
        1000 * np.sin(3 * fundamental)
        + 800 * np.sin(5 * fundamental)
        + 900 * np.sin(8 * fundamental)
    )
    fading = 0.18 if middle == "weak" else 0.28
    wave = _fm(audio * (1 + 0.56 * np.sin(7 * phase))) * (1 + fading * np.sin(46 * phase))
    centre = slice(N // 3, 2 * N // 3)
    if middle == "dropout":
        wave[centre] = 0
    elif middle == "am":
        wave[centre] = 1 + 0.55 * np.sin(1200 * phase[centre])
    elif middle == "fsk":
        wave[centre] = _fsk(2400, 1, 0, 634)[centre]
    elif middle == "four":
        wave[centre] = _fm(_four_level_audio(RATE, 4800, 1944))[centre]
    noise = 0.55 if middle == "weak" else 0.05
    result = analyze_signal(_iq(wave, noise=noise), RATE, VFO, 24000)
    if middle == "weak":
        assert 12 < result.snr_db < 15
        assert analyze_signal(_iq(wave, noise=0.8), RATE, VFO, 24000).candidate is None
    if middle in ("voiced", "weak"):
        assert result.candidate == "nfm"
        assert result.agreeing_windows == 3
        assert result.deviation_hz is None
    else:
        assert result.candidate is None


def test_weak_shaped_bpsk_in_a_wide_search_window():
    # Envelope timing is measurable after isolating the occupied band.
    rng = np.random.default_rng(2)
    pulses = np.zeros(N)
    pulses[::80] = rng.choice([-1, 1], size=len(pulses[::80]))
    normalized = abs(np.fft.fftfreq(N)) * 80
    transition = np.clip((normalized - 0.25) / 0.5, 0, 1)
    wave = np.fft.ifft(np.fft.fft(pulses) * np.cos(np.pi / 2 * transition)) * 80
    result = analyze_signal(_iq(wave, offset=VFO - 411, noise=2, seed=33), RATE, VFO, 10000)
    assert 7 < result.snr_db < 12
    assert result.candidate == "bpsk"
    assert result.baud_rate == pytest.approx(1200, abs=1)


@pytest.mark.parametrize("high", [2100, 2200])
def test_alternate_low_tone_does_not_select_bell_or_voice(high):
    tones = np.where(_bits(1200, 44) > 0, high, 1300)
    wave = _fm(2500 * np.sin(2 * np.pi * np.cumsum(tones) / RATE))
    result = analyze_signal(_iq(wave), RATE, VFO, 16000)
    assert result.candidate not in ("afsk", "nfm")


@pytest.mark.parametrize("baud", [600, 1200])
def test_slow_gaussian_data_is_not_voice(baud):
    wave = _fsk(baud, 1600 / baud, 0.44, 413)
    result = analyze_signal(_iq(wave), RATE, VFO, 8000)
    assert result.status == "detected"
    assert result.candidate != "nfm"


@pytest.mark.parametrize("second", [0.05, 0.5])
def test_squelch_and_distorted_audio_tones_remain_analog(second):
    t = np.arange(N) / RATE
    other = 2100 if second == 0.05 else 1477
    audio = np.sin(2 * np.pi * 1050 * t) + second * np.sin(2 * np.pi * other * t)
    audio += 0.12 * np.sin(2 * np.pi * 123 * t)
    result = analyze_signal(_iq(_fm(2500 * audio)), RATE, VFO, 16000)
    assert result.candidate == "nfm"


@pytest.mark.parametrize("kind", ["four_level", "gaussian", "audio_fsk"])
def test_short_data_inside_analog_audio_vetoes_voice(kind):
    t = np.arange(N) / RATE
    audio = 1600 * np.sin(2 * np.pi * 731 * t) + 900 * np.sin(2 * np.pi * 1321 * t)
    if kind == "four_level":
        data = _four_level_audio(RATE, 4800, 1944)
    elif kind == "gaussian":
        data = 1800 * gaussian_filter1d(_bits(4800, 914), 0.44 * RATE / 4800)
    else:
        tones = 1800 + 600 * _bits(2400, 143)
        data = 2500 * np.sin(2 * np.pi * np.cumsum(tones) / RATE)
    mixed = np.where(abs(t - t.mean()) <= 0.06, data, audio)
    result = analyze_signal(_iq(_fm(mixed)), RATE, VFO, 16000)
    assert result.candidate is None
    assert result.digital_timing
