"""Independent synthetic sources and lookalikes for the VFO analyzer."""

from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, hilbert, sosfilt, sosfiltfilt

from vfos.keying import _coherent_morse, carrier_evidence
from vfos.signalanalysis import (
    _competing_clock,
    _harmonic_hum,
    _nfm_deviation,
    _possible_word_clock,
    _psk_eye,
    _psk_transitions,
    _steady_keying,
    _transition_baud,
    analyze_sequence,
    analyze_signal,
)
from vfos.waveforms import _transition_fit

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
        assert result.bandwidth_hz is not None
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
    assert analyze_signal(iq[:32768], rate, 80000, 150000).candidate is None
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
    assert result.snr_db is not None
    assert result.snr_db < 12
    assert result.candidate == "bpsk"
    assert result.baud_rate == pytest.approx(1200, abs=3)


def test_weak_chirp_preamble_below_the_peak_threshold():
    result = analyze_signal(_chirps(9, 125000, noise=3), 500000, VFO, 180000)
    assert result.peak_above_noise_db is not None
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


@pytest.mark.parametrize("mode", ["bpsk", "qpsk", "oqpsk", "8psk", "pi4"])
@pytest.mark.parametrize("rolloff", [0.25, 0.45, 0.65])
def test_filtered_constellations(mode, rolloff):
    # Build the transmit pulse in the frequency domain so the test does
    # not rely on transition detectors or a particular receiver filter.
    rng = np.random.default_rng(3467)
    period = 32
    baud = RATE / period
    order = {"bpsk": 2, "qpsk": 4, "oqpsk": 4, "8psk": 8, "pi4": 4}[mode]
    pulses = np.zeros(N, dtype=np.complex128)
    symbols = rng.integers(order, size=N // period)
    pulses[::period] = np.exp(1j * np.pi * (2 * symbols + 1) / order)
    if mode == "pi4":
        pulses[::period] = np.exp(1j * np.pi / 4 * np.cumsum(2 * symbols + 1))
    if mode == "oqpsk":
        pulses.imag = np.roll(pulses.imag, period // 2)
    normalized = abs(np.fft.fftfreq(N)) * period
    transition = np.clip((normalized - (1 - rolloff) / 2) / rolloff, 0, 1)
    response = np.cos(np.pi / 2 * transition)
    wave = np.fft.ifft(np.fft.fft(pulses) * response) * period
    result = analyze_signal(_iq(wave, offset=VFO - 141), RATE, VFO, 4 * baud)
    if mode in ("8psk", "pi4"):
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


@pytest.mark.parametrize("middle", ["voiced", "slow", "weak", "dropout", "am", "fsk", "four"])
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
    fade_rate = 9 if middle == "slow" else 46
    if middle == "slow":
        fading = 0.7
    wave = _fm(audio * (1 + 0.56 * np.sin(7 * phase))) * (1 + fading * np.sin(fade_rate * phase))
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
        assert result.snr_db is not None
        assert 12 < result.snr_db < 15
        assert analyze_signal(_iq(wave, noise=0.8), RATE, VFO, 24000).candidate is None
    if middle in ("voiced", "slow", "weak"):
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
    assert result.snr_db is not None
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


@pytest.mark.parametrize("center", [0.6, 1.4])
def test_burst_between_voting_windows_vetoes_nfm(center):
    # At 512 kS/s and 24 kHz span the three voting windows are 448 ms
    # long with 352 ms gaps. Put the entire burst inside each gap in turn.
    rate = 512000
    t = np.arange(1048576) / rate
    audio = 1600 * np.sin(2 * np.pi * 731 * t) + 900 * np.sin(2 * np.pi * 1321 * t)
    rng = np.random.default_rng(2233)
    symbols = rng.choice([-1.0, 1.0], 10000)[(t * 4800).astype(int)]
    data = 1800 * gaussian_filter1d(symbols, 0.44 * rate / 4800)
    mixed = np.where(abs(t - center) < 0.06, data, audio)
    wave = np.exp(2j * np.pi * np.cumsum(mixed) / rate)
    iq = _iq(wave, rate, 150000, noise=0.12)
    result = analyze_signal(iq, rate, 150000, 24000)
    assert result.digital_timing
    assert result.candidate is None


@pytest.mark.parametrize("baud,seed", [(7967, 3), (8000, 7), (8200, 2)])
def test_repeating_gaussian_payload_with_competing_harmonics(baud, seed):
    # The same 48 symbols repeat throughout. Noise changes which harmonic
    # wins each window, even though the underlying timing never changes.
    rate = 512000
    t = np.arange(524288) / rate
    symbols = np.random.default_rng(10468).choice([-1.0, 1.0], 48)
    signs = symbols[(t * baud).astype(int) % len(symbols)]
    hz = 1800 * gaussian_filter1d(signs, 0.44 * rate / baud)
    wave = np.exp(2j * np.pi * np.cumsum(hz) / rate)
    iq = _iq(wave, rate, 150000, noise=0.32, seed=seed)
    result = analyze_signal(iq, rate, 150000, 24000)
    assert result.candidate is None
    assert result.digital_timing


@pytest.mark.parametrize("deviation,mode", [(1800, "gfsk"), (1950, "gmsk")])
def test_repeating_gaussian_data_needs_half_index_for_gmsk(deviation, mode):
    # This 48-symbol pattern produces the same squared-IQ line spacing
    # for both deviations. Only 1950 Hz gives index 0.5 at 7800 baud.
    rate = 512000
    t = np.arange(524288) / rate
    baud = 7800
    symbols = np.random.default_rng(10468).choice([-1.0, 1.0], 48)
    signs = symbols[(t * baud).astype(int) % len(symbols)]
    hz = deviation * gaussian_filter1d(signs, 0.44 * rate / baud)
    wave = np.exp(2j * np.pi * np.cumsum(hz) / rate)
    result = analyze_signal(_iq(wave, rate, 150000, noise=0.25, seed=0), rate, 150000, 24000)
    assert result.candidate == mode
    assert result.baud_rate == pytest.approx(baud, abs=2)
    assert result.deviation_hz == pytest.approx(deviation, rel=0.04)


@pytest.mark.parametrize("tone", [800, 1600, 1050, 1550])
def test_three_symbol_tone_ambiguity(tone):
    # Pulse shaping can leave just the fundamental of a three-symbol cycle.
    t = np.arange(N) / RATE
    wave = _fm(1750 * np.sin(2 * np.pi * tone * t))
    result = analyze_signal(_iq(wave), RATE, VFO, 16000)
    assert result.status == "detected"
    assert not result.digital_timing
    assert result.candidate == (None if tone in (800, 1600) else "nfm")


def test_slow_fading_is_not_am_audio():
    t = np.arange(N) / RATE
    wave = (1 + 0.65 * np.sin(2 * np.pi * 8 * t)) * _fm(50 * np.sin(2 * np.pi * 800 * t))
    result = analyze_signal(_iq(wave), RATE, VFO, 16000)
    assert result.status == "detected"
    assert result.candidate != "am"


def test_weak_staggered_clock_requires_alternating_axes():
    for delay, mode in ((0.5, "oqpsk"), (0, "qpsk")):
        wave = (_bits(2400, 3) + 1j * _bits(2400, 104, delay))[:131072] / np.sqrt(2)
        result = analyze_signal(_iq(wave, offset=17377, noise=0.4, seed=3), RATE, VFO, 16000)
        assert result.candidate == mode
        assert result.baud_rate == pytest.approx(2400, abs=5)


@pytest.mark.parametrize("reverse", [True, False])
def test_weak_preamble_with_split_chirp_peaks(reverse):
    iq = _chirps(9, 125000, reverse=reverse, noise=0)
    iq *= np.exp(-2j * np.pi * 320 * np.arange(len(iq)) / 500000)
    rng = np.random.default_rng(3)
    iq += np.sqrt(2) * (rng.normal(size=len(iq)) + 1j * rng.normal(size=len(iq)))
    result = analyze_signal(iq, 500000, VFO, 180000)
    assert (result.candidate == "lora") == reverse


@pytest.mark.parametrize("mode", ["cw", "ook"])
def test_keyed_carrier_in_strong_noise(mode):
    units = [2, 1, 1, 3, 3, 3, 1, 1, 1, 3, 1, 1, 2] if mode == "cw" else [1] * 21
    wave = np.repeat(np.arange(len(units)) % 2, np.array(units) * 4320)
    iq = _iq(wave, offset=17377, noise=1.8, seed=1)
    assert analyze_signal(iq, RATE, VFO, 4000).candidate == mode


def test_low_rate_weak_voice_uses_longer_windows_without_changing_psd():
    phase = 2 * np.pi * np.arange(131072) / RATE
    pitch = 130 + 35 * np.sin(3 * phase)
    fundamental = 2 * np.pi * np.cumsum(pitch) / RATE
    audio = (
        1000 * np.sin(3 * fundamental)
        + 800 * np.sin(5 * fundamental)
        + 900 * np.sin(8 * fundamental)
    )
    iq = _iq(_fm(audio * (1 + 0.56 * np.sin(7 * phase))), noise=0.4)
    result = analyze_signal(iq, RATE, VFO, 24000)
    assert result.candidate == "nfm"
    assert result.agreeing_windows == 3
    assert result.resolution_hz == RATE / 8192


@pytest.mark.parametrize("levels,spacing", [(2, 250), (2, 425), (4, 125)])
def test_frequency_changes_do_not_look_like_keying(levels, spacing):
    rng = np.random.default_rng(45)
    symbols = rng.integers(levels, size=100)
    index = (np.arange(N // 2) * (50 if levels == 2 else 31.25) / RATE).astype(int)
    wave = _fm((symbols[index] - (levels - 1) / 2) * spacing)
    result = analyze_signal(_iq(wave, noise=0.3), RATE, VFO, 4000)
    assert result.status == "detected"
    assert result.candidate not in ("cw", "ook")


@pytest.mark.parametrize("order,drift,mode", [(2, 60, "bpsk"), (4, 10, "qpsk")])
def test_drift_preserves_short_psk_votes(order, drift, mode):
    # At this span there is no decimation. Extending every window for
    # speech would smear the phase reference of a drifting constellation.
    n = 131072
    period = 20
    rng = np.random.default_rng(148)
    pulses = np.zeros(n, complex)
    symbols = rng.integers(order, size=len(pulses[::period]))
    pulses[::period] = np.exp(2j * np.pi * symbols / order)
    freq = abs(np.fft.fftfreq(n)) * period
    response = np.cos(np.pi / 2 * np.clip((freq - 0.25) / 0.5, 0, 1))
    wave = np.fft.ifft(np.fft.fft(pulses) * response) * period
    t = (np.arange(n) - n / 2) / RATE
    iq = _iq(wave * np.exp(1j * np.pi * drift * t**2), noise=0.22)
    result = analyze_signal(iq, RATE, VFO, 20000)
    assert result.candidate == mode
    assert result.baud_rate == pytest.approx(4800, abs=15)


@pytest.mark.parametrize("tone", [20, 30, 40, 60])
def test_low_frequency_am_tones(tone):
    t = np.arange(N // 2) / RATE
    iq = _iq(1 + 0.6 * np.sin(2 * np.pi * tone * t), noise=0.54)
    assert analyze_signal(iq, RATE, VFO, 16000).candidate == "am"


def test_joining_weak_gaussian_data_does_not_infer_voice():
    rate = 256000
    n = 98304
    rng = np.random.default_rng(453)
    samples = rate / 4800
    index = (np.arange(n) / samples).astype(int)
    symbols = rng.choice([-840, 840], size=index[-1] + 1)
    audio = gaussian_filter1d(symbols[index].astype(float), 0.44 * samples)
    wave = np.exp(2j * np.pi * np.cumsum(audio) / rate)
    iq = _iq(wave, rate, 30000, noise=0.68)
    blocks = np.split(iq, 2)
    result = analyze_signal(iq, rate, 30000, 16000)
    assert result.ambiguous_fm and result.candidate is None
    assert analyze_sequence(blocks, rate, 30000, 16000).candidate is None


@pytest.mark.parametrize("shift", [170, 250, 425])
@pytest.mark.parametrize("loss", [4, 6, 10])
def test_unequal_fsk_tones_are_not_keyed_silence(shift, loss):
    signs = _bits(50, 81)[: N // 2]
    wave = _fm(signs * shift / 2) * np.where(signs > 0, 1, 10 ** (-loss / 20))
    result = analyze_signal(_iq(wave, noise=0.22), RATE, VFO, 4000)
    assert result.status == "detected"
    assert result.candidate not in ("ook", "cw")


@pytest.mark.parametrize("seed,baud", [(50006, 2400), (168078, 2400), (168078, 4800)])
def test_clock_harmonic_preserves_qpsk_baud(seed, baud):
    # The first two captures have a harmonic in one or all three windows.
    # A genuine 4800 baud signal must retain its measured rate.
    wave = (_bits(baud, seed) + 1j * _bits(baud, seed + 101))[: N // 2] / np.sqrt(2)
    rng = np.random.default_rng(seed)
    offset = VFO + rng.uniform(-150, 150)
    t = np.arange(len(wave)) / RATE
    noise = rng.normal(size=len(t)) + 1j * rng.normal(size=len(t))
    iq = wave * np.exp(2j * np.pi * offset * t) + noise * np.sqrt(10) * 10 ** (-18 / 20)
    result = analyze_signal(iq.astype(np.complex64), RATE, VFO, 16000)
    assert result.candidate == "qpsk"
    assert result.baud_rate == pytest.approx(baud, abs=3)


def test_true_psk_rate_change_is_not_a_harmonic():
    first = _bits(2400, 34) + 1j * _bits(2400, 36)
    second = _bits(4800, 38) + 1j * _bits(4800, 40)
    wave = np.concatenate((first[: N // 3], second[N // 3 :])) / np.sqrt(2)
    result = analyze_signal(_iq(wave), RATE, VFO, 20000)
    assert result.candidate == "qpsk"
    assert result.baud_rate is None


def test_clipped_high_passed_audio_retains_nfm():
    noise = np.random.default_rng(0).normal(size=65536)
    band = butter(4, [300, 3000], fs=RATE, btype="bandpass", output="sos")
    audio = sosfilt(band, noise)
    limited = np.clip(audio / audio.std(), -1, 1)
    filtered = sosfilt(butter(4, 3000, fs=RATE, output="sos"), limited)
    result = analyze_signal(_iq(_fm(2500 * filtered)), RATE, VFO, 16000)
    assert result.candidate == "nfm"


def test_long_slow_four_level_data_is_not_voice():
    audio = _four_level_audio(RATE, 1200, 1500)[:131072]
    result = analyze_signal(_iq(_fm(audio)), RATE, VFO, 16000)
    assert result.ambiguous_fm and result.candidate is None


@pytest.mark.parametrize("level,gain", [(0.25, 0), (0.10, 10)])
def test_morse_with_steady_neighbor_and_receiver_gain(level, gain):
    units = [2, 1, 1, 3, 3, 3, 1, 1, 1, 3, 1, 1, 2]
    marks = np.repeat(np.arange(len(units)) % 2, np.array(units) * int(0.04 * RATE))
    t = np.arange(len(marks)) / RATE
    signal = marks + level * np.exp(2j * np.pi * 250 * t)
    # Gain rises in the gaps, lifting both the neighbor and the noise floor.
    iq = _iq(signal, noise=0.2) * 10 ** ((1 - marks) * gain / 20)
    assert analyze_signal(iq.astype(np.complex64), RATE, VFO, 4000).candidate == "cw"


def test_weak_adjacent_fsk_tone_survives_block_mixing():
    signs = _bits(50, 0)[: N // 2]
    wave = _fm(signs * 42.5) * np.where(signs > 0, 1, 0.2)
    mode, _ = carrier_evidence(_iq(wave, noise=0.15), RATE, VFO + 42.5)
    assert mode is None


def test_narrow_data_with_few_occupied_bins():
    audio = _four_level_audio(RATE, 1200, 1500)[8192:16384]
    assert _steady_keying(_fm(audio), RATE)


def test_clipped_audio_with_sub_audio_tone_is_not_steady_data():
    t = np.arange(16384) / RATE
    noise = np.random.default_rng(0).normal(size=len(t))
    audio = sosfilt(butter(4, [400, 3000], fs=RATE, btype="bandpass", output="sos"), noise)
    limited = 1700 * np.clip(audio / audio.std(), -1, 1)
    assert not _steady_keying(_fm(limited + 420 * np.cos(2 * np.pi * 100 * t)), RATE)


def test_clipped_low_frequency_audio_retains_pitch():
    noise = np.random.default_rng(0).normal(size=32768)
    audio = sosfilt(butter(3, 3000, fs=RATE, output="sos"), noise)
    # A delayed copy adds pitch at 120 Hz without a dominant single line.
    pitched = audio + np.roll(audio, RATE // 120)
    limited = 1800 * np.clip(pitched / pitched.std(), -0.9, 0.9)
    assert not _steady_keying(_fm(limited), RATE)


def test_partial_four_level_burst_between_fm_votes():
    rate = 1024000
    t = np.arange(N) / rate
    voice = 1600 * np.sin(2 * np.pi * 731 * t) + 900 * np.sin(2 * np.pi * 1321 * t)
    data = _four_level_audio(rate, 3200, 1500)
    # A complete steady section is visible only between voting windows.
    mixed = np.where((t >= 0.15 * N / rate) & (t < 0.5 * N / rate), data, voice)
    iq = _iq(np.exp(2j * np.pi * np.cumsum(mixed) / rate), rate, 80000, noise=0.45)
    result = analyze_signal(iq, rate, 80000, 16000)
    assert result.ambiguous_fm and result.candidate is None


@pytest.mark.parametrize("baud,seed", [(31.25, 0), (45.45, 1)])
def test_close_unequal_fsk_is_not_on_off_keying(baud, seed):
    signs = _bits(baud, seed)[: N // 2]
    wave = _fm(signs * 31.25) * np.where(signs > 0, 1, 0.2)
    result = analyze_signal(_iq(wave, noise=0.15), RATE, VFO, 4000)
    assert result.status == "detected"
    assert result.candidate not in ("ook", "cw")


def test_nfm_swing_includes_a_short_louder_passage_between_votes():
    t = np.arange(N // 2) / RATE
    audio = 1300 * np.sin(2 * np.pi * t * 731) + 500 * np.sin(2 * np.pi * t * 1321)
    audio *= np.where(abs(t - 0.42) < 0.05, 1.6, 1)
    result = analyze_signal(_iq(_fm(audio), noise=0.08, seed=0), RATE, VFO, 16000)
    assert result.candidate == "nfm"
    expected = np.ptp(np.percentile(audio, [0.5, 99.5])) / 2
    assert result.deviation_hz == pytest.approx(expected, rel=0.05)


def test_data_between_voice_votes_in_a_long_observation():
    t = np.arange(N) / RATE
    voice = 1600 * np.sin(2 * np.pi * 731 * t) + 900 * np.sin(2 * np.pi * 1321 * t)
    data = _four_level_audio(RATE, 1200, 1500)
    audio = np.where((t > 0.14 * N / RATE) & (t < 0.34 * N / RATE), data, voice)
    result = analyze_signal(_iq(_fm(audio)), RATE, VFO, 16000)
    assert result.ambiguous_fm and result.candidate is None


@pytest.mark.parametrize(
    "rate,baud,seed,snr,pattern",
    [
        (256000, 4800, 1, 18, "random"),
        (96000, 1200, 0, 15, "manchester"),
        (1024000, 2400, 0, 20, "idle"),
    ],
)
def test_psk_rate_survives_repeated_symbols_and_clock_harmonics(rate, baud, seed, snr, pattern):
    rng = np.random.default_rng(seed)
    symbols = rng.choice([-1.0, 1.0], (2, 4096))
    if pattern == "manchester":
        symbols = np.stack([symbols, -symbols], axis=2).reshape(2, -1)
    if pattern == "idle":
        # Repeated pairs between data blocks make half the clock prominent.
        idle = np.arange(4096) % 250 < 175
        symbols[:, idle] = np.tile([1, 1, -1, -1], 1024)[idle]
        wave = symbols[0]
    else:
        wave = symbols[0] + 1j * symbols[1]
    t = np.arange(524288 if pattern == "idle" else 131072) / rate
    wave = wave[(t * baud).astype(int)]
    noise = np.sqrt(rate / (4 * baud) * 10 ** (-snr / 10))
    errors = rng.normal(size=len(t)) + 1j * rng.normal(size=len(t))
    center = 0.18 * rate
    iq = wave / np.std(wave) * np.exp(2j * np.pi * center * t) + noise * errors
    result = analyze_signal(iq.astype(np.complex64), rate, center, max(16000, 6 * baud))
    assert result.candidate == ("bpsk" if pattern == "idle" else "qpsk")
    assert result.baud_rate == pytest.approx(baud, abs=3)


@pytest.mark.parametrize("interference", ["gap", "spur"])
def test_nfm_deviation_excludes_unstable_carrier_between_votes(interference):
    t = np.arange(N // 2) / RATE
    audio = 1000 * np.sin(2 * np.pi * t * 731) + 500 * np.sin(2 * np.pi * t * 1321)
    wave = _fm(audio)
    disturbed = abs(t - 0.42) < 0.02
    if interference == "gap":
        wave[disturbed] = 0
    else:
        wave[disturbed] += 1.5 * np.exp(2j * np.pi * t[disturbed] * 5000)
    result = analyze_signal(_iq(wave, noise=0.06, seed=0), RATE, VFO, 16000)
    assert result.candidate == "nfm"
    expected = np.ptp(np.percentile(audio, [0.5, 99.5])) / 2
    assert result.deviation_hz == pytest.approx(expected, rel=0.08)


def test_idle_heavy_qpsk_keeps_quadrature_and_full_rate():
    rng = np.random.default_rng(0)
    symbols = rng.choice([-1.0, 1.0], (2, 4096))
    idle = np.arange(4096) % 200 < 140
    symbols[:, idle] = np.tile([1, 1, -1, -1], 1024)[idle]
    t = np.arange(N // 2) / RATE
    wave = (symbols[0] + 1j * symbols[1])[(t * 2400).astype(int)] / np.sqrt(2)
    result = analyze_signal(_iq(wave, noise=0.24, seed=0), RATE, VFO, 16000)
    assert result.candidate == "qpsk"
    assert result.baud_rate == pytest.approx(2400, abs=3)


def test_differential_pi_over_four_is_not_ordinary_qpsk():
    rng = np.random.default_rng(0)
    changes = rng.choice([1, -1, 3, -3], 4096)
    t = np.arange(N // 2) / RATE
    wave = np.exp(1j * np.pi / 4 * np.cumsum(changes))[(t * 2400).astype(int)]
    result = analyze_signal(_iq(wave, noise=0.1, seed=0), RATE, VFO, 16000)
    assert result.digital_timing and result.candidate is None and result.baud_rate is None


def test_noise_does_not_inflate_narrow_fm_deviation():
    t = np.arange(N // 2) / RATE
    audio = 420 * np.sin(2 * np.pi * t * 700) + 280 * np.sin(2 * np.pi * t * 1900)
    result = analyze_signal(_iq(_fm(audio), noise=0.26, seed=0), RATE, VFO, 16000)
    assert result.candidate == "nfm"
    assert result.deviation_hz == pytest.approx(700, rel=0.2)


def test_loud_clipped_fm_does_not_wrap_into_steady_data():
    noise = np.random.default_rng(0).normal(size=16384)
    band = butter(4, [300, 3000], fs=RATE, btype="bandpass", output="sos")
    audio = sosfilt(band, noise)
    t = np.arange(len(audio)) / RATE
    limited = np.clip(0.5 * audio / audio.std(), -1, 1)
    assert not _steady_keying(_fm(5000 * limited + 430 * np.sin(2 * np.pi * 123 * t)), RATE)


def test_weak_phase_continuous_morse_versus_fading_carrier():
    units = [2, 1, 1, 3, 3, 3, 1, 1, 1, 3, 1, 1, 2]
    marks = np.repeat(np.arange(len(units)) % 2, np.array(units) * int(0.04 * RATE))
    t = np.arange(len(marks)) / RATE
    fading = 0.5 + 0.5 * np.sin(2 * np.pi * 12 * t)
    for wave in (np.ones_like(t), fading):
        result = analyze_signal(_iq(wave, noise=3.5), RATE, VFO, 4000)
        assert result.candidate not in ("cw", "ook")
    result = analyze_signal(_iq(marks, noise=3.5), RATE, VFO, 4000)
    assert result.candidate == "cw"


@pytest.mark.parametrize(
    "shift,seed,length",
    [
        (62.5, 0, N // 2),
        (170, 0, N // 2),
        (450, 0, N // 2),
        (85, 3, N // 2),
        (85, 61, N // 4),
        (170, 61, N // 4),
    ],
)
def test_weak_fsk_space_is_not_ook(shift, seed, length):
    rng = np.random.default_rng(seed)
    t = np.arange(length) / RATE
    state = rng.integers(2, size=128)[(t * 31.25).astype(int)]
    wave = _fm((state - 0.5) * shift) * np.where(state, 1, 0.16)
    noise = rng.normal(size=len(t)) + 1j * rng.normal(size=len(t))
    iq = wave * np.exp(2j * np.pi * VFO * t) + 1.7 * noise
    result = analyze_signal(iq.astype(np.complex64), RATE, VFO, 4000)
    assert result.status == "detected"
    assert result.candidate not in ("cw", "ook")


def test_small_two_tone_swing_rejects_out_of_band_discriminator_noise():
    t = np.arange(N // 2) / RATE
    audio = 390 * np.sin(2 * np.pi * 500 * t) + 210 * np.sin(2 * np.pi * 1300 * t + 1)
    result = analyze_signal(_iq(_fm(audio), noise=0.26, seed=0), RATE, VFO, 16000)
    assert result.candidate == "nfm"
    expected = np.ptp(np.percentile(audio, [0.5, 99.5])) / 2
    assert result.deviation_hz == pytest.approx(expected, rel=0.2)


@pytest.mark.parametrize("baud,spur,noise", [(1200, 0, 0.5), (2400, 0.25, 0.3), (2400, 0.4, 0.3)])
def test_psk_phase_clock_survives_noise_and_interferer(baud, spur, noise):
    rng = np.random.default_rng(0)
    t = np.arange(N // 2) / RATE
    symbols = rng.choice([-1.0, 1.0], (2, 4096))
    wave = symbols[0][(t * baud).astype(int)]
    # A nearby tone can supply a stronger envelope clock than the data.
    spacing = 1.2 if spur == 0.4 else 1.6
    wave = wave + spur * np.exp(2j * np.pi * baud * spacing * t)
    errors = rng.normal(size=len(t)) + 1j * rng.normal(size=len(t))
    iq = wave * np.exp(2j * np.pi * VFO * t) + noise * errors
    result = analyze_signal(iq.astype(np.complex64), RATE, VFO, 16000)
    assert result.candidate == "bpsk"
    assert result.baud_rate == pytest.approx(baud, abs=3)


@pytest.mark.parametrize("slope", [-3, 3])
def test_receiver_slope_does_not_turn_bpsk_into_quadrature(slope):
    # A tilted passband moves the centroid away from the carrier, adding
    # a common rotation to otherwise binary transitions.
    t = np.arange(N // 2) / RATE
    signs = _bits(2400, 30)[: len(t)]
    frequencies = np.fft.fftfreq(len(t), 1 / RATE)
    gain = 10 ** (np.clip(frequencies / 2400, -2, 2) * slope / 20)
    wave = np.fft.ifft(np.fft.fft(signs) * gain)
    iq = _iq(wave / np.std(wave), noise=0.32, seed=30)
    result = analyze_signal(iq, RATE, VFO, 16000)
    assert result.candidate == "bpsk"
    assert result.baud_rate == pytest.approx(2400, abs=3)


def _shaped_symbols(symbols, baud, length):
    period = RATE // baud
    pulses = np.zeros(length, dtype=complex)
    pulses[::period] = symbols[: len(pulses[::period])]
    freq = abs(np.fft.fftfreq(length)) * period
    response = np.cos(0.5 * np.pi * np.clip((freq - 0.325) / 0.35, 0, 1))
    return np.fft.ifft(np.fft.fft(pulses) * response) * period


@pytest.mark.parametrize("pattern,seed", [("constant", 0), ("flags", 0), ("shaped", 1)])
def test_idle_symbols_do_not_hide_psk_transitions(pattern, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(N // 2) / RATE
    baud = 2400 if pattern == "shaped" else 1200
    data = rng.choice([-1.0, 1.0], (2, 4096))
    # The axes share the same idle pattern but carry independent data.
    idle = np.arange(4096) % 200 < (180 if pattern == "constant" else 140)
    word = [1] if pattern == "constant" else [1, -1, -1, -1, -1, -1, -1, 1]
    data[:, idle] = np.resize(word, 4096)[idle]
    symbols = data[0] if pattern == "constant" else (data[0] + 1j * data[1]) / np.sqrt(2)
    if pattern == "shaped":
        wave = _shaped_symbols(symbols, baud, len(t))
    else:
        wave = symbols[(t * baud).astype(int)]
    noise = np.sqrt(RATE / (400 * baud))
    errors = rng.normal(size=len(t)) + 1j * rng.normal(size=len(t))
    iq = wave * np.exp(2j * np.pi * VFO * t) + noise * errors
    result = analyze_signal(iq.astype(np.complex64), RATE, VFO, 16000)
    if pattern == "constant":
        assert result.candidate not in ("am", "nfm")
    else:
        assert result.candidate == "qpsk"
        if pattern == "shaped":
            assert result.baud_rate == pytest.approx(baud, abs=3)


def test_switching_shaped_psk_has_no_single_rate():
    rng = np.random.default_rng(7)
    length = N // 2

    def shaped(baud):
        i, q = rng.choice([-1.0, 1.0], (2, 4096))
        return _shaped_symbols((i + 1j * q) / np.sqrt(2), baud, length)

    # Each voting window contains both clocks in alternating bursts.
    wave = np.where((np.arange(length) // int(0.05 * length)) % 2, shaped(2400), shaped(1200))
    errors = rng.normal(size=length) + 1j * rng.normal(size=length)
    iq = wave * np.exp(2j * np.pi * VFO * np.arange(length) / RATE) + np.sqrt(0.1) * errors
    result = analyze_signal(iq.astype(np.complex64), RATE, VFO, 16000)
    assert result.candidate == "qpsk"
    assert result.baud_rate is None


@pytest.mark.parametrize("sigma,mode", [(0.15, "gfsk"), (0, "fsk")])
def test_consistent_fsk_edges_near_shaping_threshold(sigma, mode):
    # At 18 dB one of three shaped windows falls just below the cutoff.
    seed = 165002
    rng = np.random.default_rng(seed)
    wave = _fsk(2400, 1, sigma, seed)[: N // 2]
    t = np.arange(len(wave)) / RATE
    wave *= np.exp(2j * np.pi * (VFO + rng.uniform(-150, 150)) * t)
    noise = rng.normal(size=len(wave)) + 1j * rng.normal(size=len(wave))
    iq = wave + np.sqrt(RATE / (2 * 4800)) * 10 ** (-18 / 20) * noise
    result = analyze_signal(iq.astype(np.complex64), RATE, VFO, 14400)
    assert result.candidate == mode
    assert result.baud_rate == pytest.approx(2400, abs=3)
    assert result.deviation_hz == pytest.approx(1200, abs=3)


@pytest.mark.parametrize("disturbance", ["fade", "gain", "beating", "mostly beating"])
def test_nfm_deviation_excludes_unstable_intervals(disturbance):
    t = np.arange(RATE) / RATE
    affected = t < (0.6 if disturbance == "mostly beating" else 0.1)
    swing = np.where(affected, 4500, 1900)
    wave = _fm(swing * np.sin(2 * np.pi * 850 * t))
    if disturbance in ("fade", "gain"):
        wave[affected] *= 0.3 if disturbance == "fade" else 1.6
    else:
        # Two carriers can beat around a plausible mean amplitude.
        tone = np.exp(2j * np.pi * 4300 * t[affected])
        wave[affected] = 0.4 * tone + 0.6 * tone.conj()
    deviation = _nfm_deviation(wave, RATE, 0, 4800, 8000)
    if disturbance == "mostly beating":
        assert deviation is None
    else:
        assert deviation == pytest.approx(1900, rel=0.02)


def test_coherent_morse_requires_abrupt_edges_and_quiet_spaces():
    units = [2, 1, 1, 3, 3, 3, 1, 1, 1, 3, 1, 1, 2]
    marks = np.repeat(np.arange(len(units)) % 2, np.array(units) * 30)
    # These have identical timing after slicing at half amplitude.
    slow = np.convolve(marks, np.ones(14) / 14, "same")
    slow += 0.05 * np.random.default_rng(2).normal(size=len(marks))
    tone = 0.09 * np.exp(0.72j * np.arange(len(marks)))
    assert _coherent_morse(marks, 0.002) is not None
    assert _coherent_morse(slow, 0.002) is None
    assert _coherent_morse(marks + tone * (1 - marks), 0.002) is None


def test_transition_clock_requires_opposite_symbols_and_both_parities():
    rng = np.random.default_rng(11)
    symbols = rng.integers(4, size=1024)
    turns = np.cumsum(rng.choice([-1, 0, 1], size=len(symbols)))

    def estimate(data):
        wave = np.repeat(np.exp(0.5j * np.pi * data), 40)
        return _transition_baud([wave] * 3, RATE, 7200, "qpsk")

    assert estimate(symbols) == ("qpsk", pytest.approx(2400, abs=3))
    # Quarter turns alone do not rule out staggered transitions.
    assert estimate(turns) == ("qpsk", None)
    # A strong clock elsewhere must not mask a paired-symbol interval.
    symbols[200:400:2] = symbols[201:400:2]
    assert estimate(symbols) == ("qpsk", None)


def test_am_envelope_zero_crossings_are_not_idle_psk():
    t = np.arange(N // 2) / RATE
    # Deep modulation can reverse phase briefly at low amplitude.
    tones = np.random.default_rng(0).uniform(200, 2200, 3)
    wave = 1 + 0.45 * sum(np.sin(2 * np.pi * f * t) for f in tones)
    result = analyze_signal(_iq(wave, noise=0.16), RATE, VFO, 14400)
    assert result.candidate == "am"
    assert not result.digital_timing


@pytest.mark.parametrize("deviation", [600, 1200])
def test_filtered_rectangular_fsk_preserves_rate_without_gaussian_hint(deviation):
    baud = 2400
    wave = _fm(_bits(baud, 0)[: N // 2] * deviation)
    # Receiver filtering rounds the frequency steps after modulation.
    # Gaussian shaping instead smooths them before phase integration.
    taps = butter(4, 0.64 * baud + deviation, fs=RATE, output="sos")
    result = analyze_signal(_iq(sosfiltfilt(taps, wave), noise=0.16), RATE, VFO, 14400)
    assert result.candidate == "fsk"
    assert result.baud_rate == pytest.approx(baud, abs=3)
    assert result.deviation_hz == pytest.approx(deviation, abs=3)


@pytest.mark.parametrize("second_rate", [1920, 3200, 3600])
def test_two_psk_clocks_do_not_imply_a_faster_clock(second_rate):
    rng = np.random.default_rng(0)
    t = np.arange(32768) / RATE

    def wave(baud):
        data = rng.integers(4, size=2048)
        return np.exp(0.5j * np.pi * data[(t * baud).astype(int)])

    # Both parities have transitions at 4800 baud. A second rate above
    # 2400 can even create short runs of consecutive changes.
    channel = np.where((t % 0.1) < 0.08, wave(2400), wave(second_rate))
    mode, baud = _psk_transitions([channel] * 3, RATE, "qpsk", 2400, 12000)
    assert mode == "qpsk"
    assert baud is None


def test_idle_word_harmonic_does_not_have_a_stable_eye():
    data = np.random.default_rng(12).choice([-1.0, 1.0], 4096)
    data[:600] = np.resize([-1.0, -1.0, -1.0, 1.0, -1.0, 1.0], 600)
    channel = _shaped_symbols(data, 2400, 40960)
    # The fifth harmonic of the six-symbol idle word is strong at
    # 2000 Hz but its sample centers slip through the payload.
    _, ambiguous = _psk_eye(channel, RATE, 2000)
    assert ambiguous
    _, ambiguous = _psk_eye(channel, RATE, 2400)
    assert not ambiguous


@pytest.mark.parametrize("seed", [16315, 16321, 165003])
def test_steady_weak_bpsk_does_not_look_like_a_rate_switch(seed):
    baud = 2400
    rng = np.random.default_rng(seed)
    t = np.arange(N // 2) / RATE
    wave = _bits(baud, seed)[: len(t)]
    iq = wave * np.exp(2j * np.pi * (VFO + rng.uniform(-150, 150)) * t)
    noise = rng.normal(size=len(t)) + 1j * rng.normal(size=len(t))
    # 9 dB in a 4800 Hz reference band leaves a noisy eye throughout.
    iq += noise * np.sqrt(RATE / (4 * baud)) * 10 ** (-9 / 20)
    result = analyze_signal(iq.astype(np.complex64), RATE, VFO, 16000)
    assert result.candidate == "bpsk"
    assert result.baud_rate == pytest.approx(baud, abs=3)


@pytest.mark.parametrize("frequency", [60, 100, 120, 150, 180])
def test_fm_hum_harmonics_are_not_binary_data(frequency):
    t = np.arange(N // 2) / RATE
    phase = 2 * np.pi * frequency * t
    hum = np.sin(phase) + 0.4 * np.sin(2 * phase + (1.5 if frequency == 60 else 1.35))
    result = analyze_signal(_iq(_fm(1260 * hum), noise=0.08), RATE, VFO, 16000)
    assert result.candidate not in ("fsk", "gfsk", "gmsk")
    assert result.baud_rate is None


@pytest.mark.parametrize("impairment", ["gaps", "gain"])
def test_single_rate_shaped_bpsk_survives_level_changes(impairment):
    rng = np.random.default_rng(0)
    t = np.arange(N // 2) / RATE
    channel = _shaped_symbols(rng.choice([-1.0, 1.0], 4096), 2400, len(t))
    if impairment == "gaps":
        channel[(t % 0.13) < 0.008] = 0
    else:
        channel[(t % 0.13) < 0.05] *= 0.6
    result = analyze_signal(_iq(channel, noise=0.19, seed=0), RATE, VFO, 16000)
    assert result.candidate == "bpsk"
    assert result.baud_rate == pytest.approx(2400, abs=3)


def test_competing_psk_clock_dominates_only_part_of_a_capture():
    rng = np.random.default_rng(3)
    fast = _shaped_symbols(rng.choice([-1.0, 1.0], 4096), 2400, RATE)
    slow = _shaped_symbols(rng.choice([-1.0, 1.0], 4096), 1600, RATE)
    assert _competing_clock(fast, RATE, 2400) is None
    fast[RATE // 2 :] = slow[RATE // 2 :]
    assert _competing_clock(fast, RATE, 2400) == pytest.approx(1600, abs=2)


def test_repeating_word_line_is_not_a_symbol_rate():
    rng = np.random.default_rng(3)
    data = np.resize(rng.choice([-1.0, 1.0], 63), 4096)
    wave = _shaped_symbols(data, 2400, 40960)
    assert not _possible_word_clock(wave, RATE, 2400, 2800)
    assert _possible_word_clock(wave, RATE, 2400 * 10 / 63, 2800)


@pytest.mark.parametrize("mode", ["bpsk", "qpsk"])
def test_rectangular_psk_does_not_use_a_common_harmonic(mode):
    rng = np.random.default_rng(1)
    t = np.arange(25000) / RATE

    def wave(baud):
        count = 2 if mode == "bpsk" else 4
        data = rng.integers(count, size=4096)
        return np.exp(2j * np.pi / count * data[(t * baud).astype(int)])

    if mode == "bpsk":
        channel = np.where(t < 0.24, wave(600), wave(900))
        clock = 600
    else:
        channel = np.where(t % 0.1 < 0.05, wave(2400), wave(1600))
        clock = 4800
    assert _psk_transitions([channel] * 3, RATE, mode, clock, 8000) == (mode, None)


def test_weak_fm_tone_deviation_excludes_noise_tails():
    rng = np.random.default_rng(3)
    t = np.arange(25000) / RATE
    noise = rng.normal(size=len(t)) + 1j * rng.normal(size=len(t))
    wave = _fm(546 * np.sin(2 * np.pi * 180 * t)) + 0.25 * noise
    assert _nfm_deviation(wave, RATE, 0, 760, 8000) == pytest.approx(546, rel=0.05)


def test_third_harmonic_does_not_hide_hum():
    phase = 2 * np.pi * 100 * np.arange(16384) / RATE
    hum = np.sin(phase) + 0.14 * np.sin(2 * phase) + 0.22 * np.sin(3 * phase)
    assert _harmonic_hum(hum, RATE)


@pytest.mark.parametrize("word", ["1110", "0001001111", "1011100110000111"])
def test_asymmetric_fsk_word_uses_symbol_rate(word):
    t = np.arange(N // 2) / RATE
    states = np.array([1 if bit == "1" else -1 for bit in word])
    audio = 1260 * states[(750 * t).astype(int) % len(word)]
    result = analyze_signal(_iq(_fm(audio), noise=0.32), RATE, VFO, 6400)
    assert result.candidate == "fsk"
    assert result.baud_rate == pytest.approx(750, rel=0.02)
    assert result.deviation_hz == pytest.approx(1260, rel=0.08)


@pytest.mark.parametrize("seed", [1, 3])
def test_weak_keying_is_not_a_steady_carrier(seed):
    wave = np.repeat(np.arange(21) % 2, 4320)
    weak = _iq(wave, noise=3.3, seed=seed)
    assert analyze_signal(weak, RATE, VFO, 4000).candidate in (None, "ook")
    steady = _iq(np.ones_like(wave), noise=3.3, seed=seed)
    assert analyze_signal(steady, RATE, VFO, 4000).candidate == "carrier"


@pytest.mark.parametrize("mode,count", [("bpsk", 2), ("qpsk", 4)])
def test_paired_symbols_do_not_set_half_the_shaped_clock(mode, count):
    rng = np.random.default_rng(3)
    symbols = np.exp(2j * np.pi * rng.integers(count, size=4096) / count)
    idle = np.arange(len(symbols)) % 100 < 80
    symbols[idle] = np.repeat(symbols[::2], 2)[idle]
    iq = _iq(_shaped_symbols(symbols, 2400, N // 2), noise=0.38, seed=3)
    result = analyze_signal(iq, RATE, VFO, 14000)
    assert result.candidate == mode
    assert result.baud_rate is None or result.baud_rate == pytest.approx(2400, rel=0.02)


def test_alternating_three_and_four_symbol_runs_do_not_set_a_false_clock():
    t = np.arange(N // 2) / RATE
    audio = np.where((1200 * t).astype(int) % 7 < 3, -1800, 1800)
    result = analyze_signal(_iq(_fm(audio), noise=0.32), RATE, VFO, 9600)
    assert result.candidate == "fsk"
    assert result.baud_rate is None or result.baud_rate == pytest.approx(1200, rel=0.02)


def test_coherent_fsk_rejects_a_clock_fifty_percent_too_fast():
    # At the faster clock, some sharp edges bisect estimated symbols
    # even though the median transition profile appears convincing.
    word = [2 * int(bit) - 1 for bit in "010010000001000011"]
    frequency = np.repeat(np.resize(word, 500), 60)
    assert _transition_fit(frequency, 40) is None


@pytest.mark.parametrize("word,baud,index", [("00001010", 660, 3.15), ("0001100011", 717, 1.06)])
def test_fsk_deviation_survives_unbalanced_or_ambiguous_timing(word, baud, index):
    rate = 48000
    t = np.arange(90918) / rate
    states = np.array([2 * int(bit) - 1 for bit in word])
    deviation = baud * index / 2
    hz = deviation * states[(t * baud).astype(int) % len(word)]
    iq = _iq(np.exp(2j * np.pi * np.cumsum(hz) / rate), rate, 8160, 0.17, 8)
    result = analyze_signal(iq, rate, 8160, 6000)
    assert result.candidate == "fsk"
    assert result.deviation_hz == pytest.approx(deviation, rel=0.08)
    assert result.baud_rate is None or result.baud_rate == pytest.approx(baud, rel=0.02)


@pytest.mark.parametrize("bits,stop", [(7, 1.42), (8, 1.5), (8, 1), (8, 2)])
def test_serial_fsk_rate_is_independent_of_stop_bit_length(bits, stop):
    rng = np.random.default_rng(3)
    rows = np.ones((1024, bits + 2))
    rows[:, 0] = -1
    rows[:, 1:-1] = rng.choice([-1, 1], (len(rows), bits))
    # Continuous keying without gaps makes the character rate prominent.
    rate = 48000
    frame = bits + 1 + stop
    symbols = np.arange(115200) / rate * 300
    column = np.minimum((symbols % frame).astype(int), bits + 1)
    states = rows[(symbols / frame).astype(int), column]
    wave = np.exp(2j * np.pi * 212.5 / rate * np.cumsum(states))
    result = analyze_signal(_iq(wave, rate, 8000, 0.14, 3), rate, 8000, 3200)
    assert result.candidate == "fsk"
    assert result.baud_rate == pytest.approx(300, rel=0.02)
