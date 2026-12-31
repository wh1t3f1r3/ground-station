"""Known IQ sources for exercising the same analyzer used by the SigMF tool."""

import json
from dataclasses import replace

import numpy as np
import pytest

from tools import identifysignal
from tools.identifysignal import analyze_recording
from vfos import signalanalysis
from vfos.signalanalysis import MAX_SAMPLES, analyze_signal

RATE = 96000
COUNT = 131072
SPAN = 16000
VFO = 20000
CENTRE = 437000000
OFFSET = 342
TIME = np.arange(COUNT) / RATE


def _source(mode, seed=0, frequency=VFO + OFFSET):
    rng = np.random.default_rng(seed)
    noise = (rng.normal(size=COUNT) + 1j * rng.normal(size=COUNT)) * 0.1
    carrier = np.exp(2j * np.pi * frequency * TIME)
    if mode == "noise":
        return noise.astype(np.complex64)
    if mode == "am":
        carrier *= 1 + 0.6 * np.cos(2 * np.pi * 1500 * TIME)
    if mode in ("bpsk", "qpsk"):
        order = 2 if mode == "bpsk" else 4
        symbols = rng.integers(order, size=COUNT // 64)
        carrier *= np.repeat(np.exp(2j * np.pi * symbols / order), 64)
    if mode == "fsk":
        signs = np.repeat(rng.choice([-1, 1], COUNT // 64), 64)
        carrier *= np.exp(2j * np.pi * np.cumsum(signs) * 2400 / RATE)
    return (carrier + noise).astype(np.complex64)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("mode", ["carrier", "am", "bpsk", "qpsk", "fsk"])
def test_isolated_sources(mode, seed):
    samples = _source(mode, seed)
    samples.flags.writeable = False
    result = analyze_signal(samples, RATE, VFO, SPAN)
    assert result.status == "detected"
    assert result.candidate == mode
    assert result.offset_hz == pytest.approx(OFFSET, abs=60)
    if mode == "am":
        assert result.bandwidth_hz == pytest.approx(3000, abs=60)
        # Signal power 1 + 0.6**2/2, noise power 0.02 spread over 96 kHz.
        expected = 10 * np.log10(1.18 / (0.02 * 3000 / RATE))
        assert result.snr_db == pytest.approx(expected, abs=1)


@pytest.mark.parametrize("seed", range(5))
def test_noise_dc_and_an_adjacent_carrier_do_not_become_candidates(seed):
    for samples in (_source("noise", seed) + 2j, _source("carrier", seed, 29000)):
        result = analyze_signal(samples, RATE, VFO, SPAN)
        assert result.status == "no_signal"
        assert result.candidate is None
    assert analyze_signal(_source("noise", seed) + 2j, RATE, 0, SPAN).status == "no_signal"


def test_simultaneous_carriers_are_not_frequency_switching():
    pair = _source("carrier", 0, 21000) + _source("carrier", 1, 18500)
    assert analyze_signal(pair, RATE, VFO, SPAN).candidate is None


@pytest.mark.parametrize("spacing", [-4500, -1100, 600, 2500])
def test_unequal_carriers_do_not_fake_am(spacing):
    pair = _source("carrier", 0, VFO) + 0.3 * _source("carrier", 1, VFO + spacing)
    assert analyze_signal(pair, RATE, VFO, SPAN).candidate is None


def test_continuous_frequency_sweep_is_not_binary_fsk():
    fm = _source("carrier") * np.exp(3j * np.sin(2 * np.pi * 500 * TIME))
    result = analyze_signal(fm, RATE, VFO, SPAN)
    assert result.candidate == "nfm"
    assert result.baud_rate is None
    assert result.deviation_hz == pytest.approx(1500, rel=0.1)


def test_unknown_when_the_mode_changes():
    iq = _source("bpsk")
    iq[COUNT // 2 :] = _source("qpsk")[COUNT // 2 :]
    assert analyze_signal(iq, RATE, VFO, SPAN).candidate is None


def test_no_recommendation_at_band_edge():
    result = analyze_signal(_source("carrier", frequency=VFO + SPAN / 2), RATE, VFO, SPAN)
    assert result.status == "clipped"
    assert result.candidate is None


def test_snapshot_bounds():
    with pytest.raises(ValueError):
        analyze_signal(_source("am")[:100], RATE, VFO, SPAN)
    with pytest.raises(ValueError):
        analyze_signal(_source("am"), RATE, RATE / 2, SPAN)
    bad = _source("am")
    bad[1] = np.nan
    with pytest.raises(ValueError):
        analyze_signal(bad, RATE, VFO, SPAN)
    quiet = np.zeros(MAX_SAMPLES + 1, dtype=np.complex64)
    quiet[-1] = np.nan
    result = analyze_signal(quiet, RATE, VFO, SPAN)
    assert result.samples == MAX_SAMPLES
    assert result.status == "no_signal"


def _weather_snapshot(seed):
    carrier = _source("carrier", seed)
    return (carrier * np.exp(3j * np.sin(2 * np.pi * 500 * TIME))).astype(np.complex64)


@pytest.mark.parametrize("barrier", ["gap", "tuning", "end", None])
def test_wait_for_speech_in_contiguous_recording(tmp_path, monkeypatch, barrier):
    monkeypatch.setattr(identifysignal, "MAX_SAMPLES", COUNT)
    path = tmp_path / "weather.sigmf-meta"
    captures = [{"core:sample_start": 0, "core:frequency": CENTRE}]
    metadata = {
        "global": {"core:sample_rate": RATE, "core:datatype": "cf32_le"},
        "captures": captures,
    }
    if barrier == "gap":
        metadata["annotations"] = [{"core:sample_start": COUNT * 2, "core:label": "gap"}]
    if barrier == "tuning":
        captures.append({"core:sample_start": COUNT * 2, "core:frequency": CENTRE + RATE})
    path.write_text(json.dumps(metadata))
    blocks = [_source("carrier"), _weather_snapshot(42), _weather_snapshot(44)]
    if barrier == "end":
        blocks[-1] = blocks[-1][:100]
    np.concatenate(blocks).astype("<c8").tofile(path.with_suffix(".sigmf-data"))
    first = analyze_recording(path, CENTRE + VFO, SPAN)
    assert first.candidate == "carrier"
    assert analyze_recording(path, CENTRE + VFO, SPAN, snapshots=2) == first
    result = analyze_recording(path, CENTRE + VFO, SPAN, snapshots=5)
    if barrier:
        assert result == first
    else:
        assert result.candidate == "nfm"
        assert result.snapshot_index == 2
        assert result.supporting_snapshots == 2
        assert result.snr_db == analyze_signal(blocks[-1], RATE, VFO, SPAN).snr_db


@pytest.mark.parametrize("interruption", ["noise", "am", "shift"])
def test_sequence_stops_on_signal_change(interruption):
    first = _source("carrier")
    change = (
        _source("carrier", frequency=VFO + 1800)
        if interruption == "shift"
        else _source(interruption)
    )
    blocks = [first, _weather_snapshot(32), change, _weather_snapshot(35)]
    assert signalanalysis.analyze_sequence(blocks, RATE, VFO, SPAN) == analyze_signal(
        first, RATE, VFO, SPAN
    )


def test_sigmf_stops_at_retunes_and_gaps(tmp_path):
    path = tmp_path / "test.sigmf-meta"
    metadata = {
        "global": {"core:sample_rate": RATE, "core:datatype": "cf32_le"},
        "captures": [
            {"core:sample_start": COUNT, "core:frequency": CENTRE + RATE},
            {"core:sample_start": 0, "core:frequency": CENTRE},
        ],
        "annotations": [{"core:sample_start": COUNT * 2, "core:label": "gap"}],
    }
    path.write_text(json.dumps(metadata))
    first, second = _source("am"), _source("noise")
    np.concatenate([first, second, first]).astype("<c8").tofile(path.with_suffix(".sigmf-data"))
    assert analyze_recording(path, CENTRE + VFO, SPAN) == analyze_signal(first, RATE, VFO, SPAN)
    result = analyze_recording(path, CENTRE + RATE + VFO, SPAN, COUNT)
    assert result == analyze_signal(second, RATE, VFO, SPAN)
    assert analyze_recording(path, CENTRE + RATE + VFO, SPAN, COUNT * 2).candidate == "am"
    with pytest.raises(ValueError):
        analyze_recording(path, CENTRE + VFO, SPAN, COUNT - 1)


@pytest.mark.parametrize("mode", ["fsk", "bpsk", "qpsk"])
def test_weak_psk_requires_a_clock_and_very_weak_signals_are_withheld(mode):
    source = _source(mode, seed=501, frequency=VFO - 471)
    noise = _source("noise", seed=601)
    good = analyze_signal(source + 2 * noise, RATE, VFO, SPAN)
    weak = analyze_signal(source + 8 * noise, RATE, VFO, SPAN)
    assert good.candidate == mode
    assert weak.status == "detected"
    if mode == "fsk":
        assert weak.candidate is None
    else:
        # A consistent timing line now survives this moderate noise level.
        assert weak.candidate == mode
        assert weak.baud_rate == pytest.approx(1500, abs=3)
        assert weak.agreeing_windows == 3
    weaker = analyze_signal(source + 24 * noise, RATE, VFO, SPAN)
    assert weaker.status == "detected"
    assert weaker.candidate is None
    assert weaker.baud_rate is None


def test_unsigned_rtl_samples_and_incomplete_tail(tmp_path):
    path = tmp_path / "rtl.sigmf-meta"
    metadata = {
        "global": {"core:sample_rate": RATE, "core:datatype": "cu8"},
        "captures": [{"core:sample_start": 0, "core:frequency": CENTRE}],
    }
    path.write_text(json.dumps(metadata))
    iq = _source("am").view(np.float32)
    data = np.clip(np.rint(128 + 50 * iq), 0, 255).astype(np.uint8)
    path.with_suffix(".sigmf-data").write_bytes(data.tobytes() + b"\x80")
    result = analyze_recording(path, CENTRE + VFO, SPAN)
    assert result.samples == COUNT
    assert result.candidate == "am"
    assert result.offset_hz == pytest.approx(OFFSET, abs=result.resolution_hz)
    metadata["global"] = {"core:sample_rate": RATE, "core:datatype": "unknown"}
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="supported"):
        analyze_recording(path, CENTRE + VFO, SPAN)


# The sample rate is intentionally not an integer multiple of these symbol rates.
RTL_RATE = 1024000
RTL_TIME = np.arange(524288) / RTL_RATE


def _rtl(modulation, seed=712):
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=RTL_TIME.size) + 1j * rng.normal(size=RTL_TIME.size)
    return (np.exp(2j * np.pi * (VFO - 583) * RTL_TIME) * modulation + 0.11 * noise).astype(
        np.complex64
    )


def _fm(frequency):
    return np.exp(2j * np.pi * np.cumsum(frequency) / RTL_RATE)


@pytest.mark.parametrize(
    "mode, swing, span",
    [
        ("nfm", 2500, 16000),
        ("nfm", 5000, 24000),
        ("wfm", 45000, 180000),
        ("wfm", 75000, 220000),
        (None, 12000, 50000),
    ],
)
def test_two_tone_fm_with_an_ambiguous_middle_range(mode, swing, span):
    audio = 0.6 * np.sin(2 * np.pi * 731 * RTL_TIME) + 0.4 * np.cos(2 * np.pi * 1321 * RTL_TIME)
    result = analyze_signal(_rtl(_fm(swing * audio)), RTL_RATE, VFO, span)
    assert result.candidate == mode
    assert result.baud_rate is None
    if mode:
        assert result.deviation_hz == pytest.approx(swing, rel=0.1)
    else:
        assert result.deviation_hz is None


@pytest.mark.parametrize("pilot,expected", [(19000, "wfm"), (18500, None), (20000, None)])
def test_disturbed_wide_fm_envelope_requires_stereo_pilot(pilot, expected):
    phase = 2 * np.pi * RTL_TIME
    audio = 45000 * np.sin(731 * phase) + 6600 * np.cos(pilot * phase)
    fading = 1 + 0.21 * np.cos(81 * phase)
    result = analyze_signal(_rtl(fading * _fm(audio)), RTL_RATE, VFO, 220000)
    assert result.candidate == expected


@pytest.mark.parametrize("pilot,expected", [(19000, "wfm"), (18500, None)])
def test_weak_stereo_requires_pilot_and_withholds_deviation(pilot, expected):
    phase = 2 * np.pi * RTL_TIME
    audio = 65000 * np.sin(731 * phase) + 6600 * np.cos(pilot * phase)
    result = analyze_signal(_rtl(0.23 * _fm(audio)), RTL_RATE, VFO, 220000)
    assert result.snr_db is not None
    assert 10 < result.snr_db < 12
    assert result.candidate == expected
    assert result.deviation_hz is None


@pytest.mark.parametrize("baud", [1200, 2400, 4800, 9600])
@pytest.mark.parametrize("mode", ["fsk", "bpsk", "qpsk"])
def test_symbol_rate_and_fsk_deviation_at_receiver_rate(baud, mode):
    rng = np.random.default_rng(501 + baud)
    index = (RTL_TIME * baud + 0.37).astype(int)
    order = 4 if mode == "qpsk" else 2
    symbols = rng.integers(order, size=index[-1] + 1)[index]
    if mode == "fsk":
        modulation = _fm((2 * symbols - 1) * baud / 2)
    else:
        modulation = np.exp(2j * np.pi * symbols / order)
    result = analyze_signal(_rtl(modulation), RTL_RATE, VFO, baud * 6)
    assert result.candidate == mode
    assert result.baud_rate == pytest.approx(baud, rel=0.02)
    if mode == "fsk":
        assert result.deviation_hz == pytest.approx(baud / 2, rel=0.1)
    else:
        assert result.deviation_hz is None


def test_no_clock_for_a_rate_change():
    rng = np.random.default_rng(716)
    index = (RTL_TIME * 1200).astype(int)
    index[len(index) // 2 :] = (RTL_TIME[len(index) // 2 :] * 2400).astype(int)
    symbols = rng.choice([-1, 1], size=index[-1] + 1)[index]
    result = analyze_signal(_rtl(_fm(symbols * 2400)), RTL_RATE, VFO, 16000)
    assert result.candidate == "fsk"
    assert result.baud_rate is None


@pytest.mark.parametrize("direction", [-1, 1])
def test_repeating_frequency_sweeps_do_not_suggest_analog_fm(direction):
    sweep = direction * 4800 * (2 * (RTL_TIME * 10 % 1) - 1)
    result = analyze_signal(_rtl(_fm(sweep)), RTL_RATE, VFO, 48000)
    assert result.status == "detected"
    assert result.candidate is None
    assert result.deviation_hz is None


def test_sparse_peaks_do_not_define_a_channel_below_the_noise_floor():
    noise = _source("noise")
    spurs = sum(np.exp(2j * np.pi * f * TIME) for f in (VFO - 5500, VFO + 4300))
    result = analyze_signal(noise + 0.006 * spurs, RATE, VFO, SPAN)
    assert result.peak_above_noise_db is not None
    assert result.peak_above_noise_db > 6
    assert result.status == "uncertain"
    assert result.bandwidth_hz is None
    assert result.candidate is None


def _keyed(units, dot=0.04, seed=57):
    # Start and end in silence. Alternating whole marks and spaces.
    envelope = np.repeat(
        np.arange(len(units)) % 2, np.rint(np.array(units) * dot * RATE).astype(int)
    )
    t = np.arange(len(envelope)) / RATE
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=t.size) + 1j * rng.normal(size=t.size)
    return (envelope * np.exp(2j * np.pi * (VFO + OFFSET) * t) + 0.13 * noise).astype(np.complex64)


@pytest.mark.parametrize("dot", [0.03, 0.06, 0.12])
def test_keyed_carrier_with_morse_timing(dot):
    iq = _keyed([2, 1, 1, 3, 3, 3, 1, 1, 1, 3, 1, 1, 2], dot)
    result = analyze_signal(iq, RATE, VFO, 4000)
    assert result.candidate == "cw"
    assert result.baud_rate is None
    assert result.deviation_hz is None


@pytest.mark.parametrize("units", [[1] * 21, [2, 1, 1, 3, 1, 3, 1, 1, 1, 3, 2]])
def test_on_off_keying_without_morse_spacing(units):
    assert analyze_signal(_keyed(units), RATE, VFO, 4000).candidate == "ook"


def test_one_burst_is_not_evidence_of_morse():
    assert analyze_signal(_keyed([3, 6, 3]), RATE, VFO, 4000).candidate not in ("cw", "ook")


def test_a_brief_rhythm_is_not_a_persistent_digital_clock():
    energy = 1 + np.cos(2 * np.pi * 1500 * TIME)
    assert signalanalysis._persistent_clock(energy, RATE, 8000)
    energy[: COUNT // 4] = 1
    assert signalanalysis._symbol_clock(energy, RATE, 8000)
    assert not signalanalysis._persistent_clock(energy, RATE, 8000)


@pytest.mark.parametrize("span", [24000, 32000])
def test_adaptive_narrow_fm_preserves_full_span_measurements(monkeypatch, span):
    phase = 2 * np.pi * RTL_TIME
    iq = _rtl(0.12 * _fm(2600 * np.sin(731 * phase) + 850 * np.cos(1321 * phase)))
    result = analyze_signal(iq, RTL_RATE, VFO, span)
    assert result.candidate == "nfm"
    assert result.agreeing_windows == 3
    assert result.deviation_hz == pytest.approx(3450, rel=0.1)
    monkeypatch.setattr(signalanalysis, "_adaptive_nfm", lambda *args: None)
    original = analyze_signal(iq, RTL_RATE, VFO, span)
    assert original.candidate is None
    assert result.bandwidth_hz == original.bandwidth_hz
    assert result.snr_db == original.snr_db
    assert result.offset_hz == original.offset_hz


def test_adaptive_filter_disagreement_withholds_fm(monkeypatch):
    phase = 2 * np.pi * RTL_TIME
    iq = _rtl(0.12 * _fm(2600 * np.sin(731 * phase) + 850 * np.cos(1321 * phase)))
    candidate = signalanalysis._candidate
    widths = []

    def conflicting(channel, rate, bandwidth, span):
        widths.append(span)
        if span < 13000:
            return signalanalysis._Hint("fsk")
        return candidate(channel, rate, bandwidth, span)

    monkeypatch.setattr(signalanalysis, "_candidate", conflicting)
    assert analyze_signal(iq, RTL_RATE, VFO, 24000).candidate is None
    assert widths[0] == 24000
    assert widths[1] > 13000 > widths[2]


@pytest.mark.parametrize("pause", ["carrier", "silence", "other", "ctcss", "dcs"])
def test_narrow_fm_needs_two_votes_and_a_carrier_during_a_pause(pause):
    frequency = 2500 * np.sin(2 * np.pi * 750 * RTL_TIME)
    middle = (RTL_TIME > 0.15) & (RTL_TIME < 0.36)
    frequency[middle] = 0
    if pause == "ctcss":
        frequency += 375 * np.sin(2 * np.pi * 203.5 * RTL_TIME)
    if pause == "dcs":
        code = np.random.default_rng(10).choice([-1, 1], size=23)
        frequency += 375 * code[(RTL_TIME * 134.4).astype(int) % 23]
    modulation = _fm(frequency)
    if pause == "silence":
        modulation[middle] = 0
    if pause == "other":
        modulation[middle] = 1 + 0.55 * np.cos(2 * np.pi * 1200 * RTL_TIME[middle])
    result = analyze_signal(_rtl(modulation), RTL_RATE, VFO, 16000)
    if pause in ("carrier", "ctcss", "dcs"):
        assert result.candidate == "nfm"
        assert result.agreeing_windows == 2
        assert result.deviation_hz is None
    else:
        assert result.candidate is None


def test_sequence_cannot_recover_across_a_digital_veto(monkeypatch):
    pause = signalanalysis.SignalAnalysis(
        "detected", COUNT, 10, offset_hz=0, bandwidth_hz=6000, snr_db=20
    )
    fm = replace(pause, candidate="nfm")
    veto = replace(pause, digital_timing=True)
    outcomes = iter([pause, fm, pause, veto, fm])
    monkeypatch.setattr(signalanalysis, "analyze_signal", lambda *args, **kwargs: next(outcomes))
    assert signalanalysis.analyze_sequence([np.empty(COUNT)] * 4, RATE, VFO, SPAN) == pause
    assert next(outcomes) == fm


@pytest.mark.parametrize("offset", [-2500000, 2500000])
def test_high_rate_recording_translates_before_decimation(tmp_path, monkeypatch, offset):
    rate = 8000000
    monkeypatch.setattr(identifysignal, "MAX_SAMPLES", COUNT)
    path = tmp_path / "wide.sigmf-meta"
    metadata = {
        "global": {"core:sample_rate": rate, "core:datatype": "cf32_le"},
        "captures": [{"core:sample_start": 0, "core:frequency": CENTRE}],
        "annotations": [{"core:sample_start": COUNT * 8, "core:label": "gap"}],
    }
    path.write_text(json.dumps(metadata))
    t = np.arange(COUNT * 8) / rate
    carrier = np.exp(2j * np.pi * (offset + OFFSET) * t)
    # A strong station one output sample rate away would alias onto the target.
    interferer = 3 * np.exp(2j * np.pi * (offset + 1000000) * t)
    noise = np.random.default_rng(10).normal(0, 0.1, len(t))
    iq = carrier * (1 + 0.6 * np.cos(2 * np.pi * 1500 * t)) + interferer + noise
    iq.astype("<c8").tofile(path.with_suffix(".sigmf-data"))
    result = analyze_recording(path, CENTRE + offset, SPAN)
    assert result.candidate == "am"
    assert result.samples == COUNT
    assert result.offset_hz == pytest.approx(OFFSET, abs=60)
    with pytest.raises(ValueError, match="fit"):
        analyze_recording(path, CENTRE + rate / 2, SPAN)


def test_short_raw_nfm_needs_longer_observation():
    audio = 1500 * np.sin(2 * np.pi * 731 * RTL_TIME) + 1000 * np.cos(2 * np.pi * 1321 * RTL_TIME)
    samples = _rtl(_fm(audio))
    short = analyze_signal(samples[:196608], RTL_RATE, VFO, 16000)
    assert short.status == "detected"
    assert short.candidate is None
    assert analyze_signal(samples, RTL_RATE, VFO, 16000).candidate == "nfm"


@pytest.mark.parametrize("clock", [7600, 8000, 8600])
def test_sampling_line_above_channel_width_needs_steady_audio(clock):
    # Interpolation creates a coherent line at the original audio sample
    # rate. Changing speech levels should prevent it from vetoing FM.
    rate = 64000
    t = np.arange(20480) / rate
    source = np.random.default_rng(33).normal(size=3000)
    audio = 1200 * np.interp(t * clock, np.arange(len(source)), source)
    steady = np.exp(2j * np.pi * np.cumsum(audio) / rate)
    timing = signalanalysis._transition_clock(steady, rate, 7000)
    assert timing is not None
    assert timing[0] == pytest.approx(clock, abs=2)
    varying = audio * (1 + 0.25 * np.sin(2 * np.pi * 9 * t))
    channel = np.exp(2j * np.pi * np.cumsum(varying) / rate)
    assert signalanalysis._transition_clock(channel, rate, 7000) is None


def test_sequence_extends_short_unclassified_fm():
    audio = 1500 * np.sin(2 * np.pi * 731 * RTL_TIME) + 1000 * np.cos(2 * np.pi * 1321 * RTL_TIME)
    samples = _rtl(_fm(audio))[:393216]
    blocks = np.split(samples, 2)
    assert all(analyze_signal(b, RTL_RATE, VFO, SPAN).candidate is None for b in blocks)
    result = signalanalysis.analyze_sequence(blocks, RTL_RATE, VFO, SPAN)
    assert result.candidate == "nfm"
    assert result.samples == len(samples)
    assert result.supporting_snapshots == 2


@pytest.mark.parametrize("barrier", ["second", "joined", "middle"])
@pytest.mark.parametrize("reason", ["digital_timing", "ambiguous_fm"])
def test_extension_rejects_conflicting_evidence(monkeypatch, barrier, reason):
    pause = signalanalysis.SignalAnalysis(
        "detected", COUNT, 10, offset_hz=0, bandwidth_hz=6000, snr_db=20
    )
    veto = replace(
        pause, digital_timing=reason == "digital_timing", ambiguous_fm=reason == "ambiguous_fm"
    )
    before_veto = {"second": 1, "joined": 2, "middle": 3}
    outcomes = iter([pause] * before_veto[barrier] + [veto])
    monkeypatch.setattr(signalanalysis, "analyze_signal", lambda *args, **kwargs: next(outcomes))
    blocks = [np.zeros(COUNT, dtype=np.complex64)] * 3
    assert signalanalysis.analyze_sequence(blocks, RATE, VFO, SPAN) == pause


@pytest.mark.parametrize("pilot,expected", [(0, None), (6600, "wfm")])
def test_short_wide_fm_needs_stereo_pilot(pilot, expected):
    phase = 2 * np.pi * RTL_TIME
    audio = 50000 * np.sin(731 * phase) + pilot * np.cos(19000 * phase)
    iq = _rtl(_fm(audio))[:131072]
    assert analyze_signal(iq, RTL_RATE, VFO, 220000).candidate == expected


@pytest.mark.parametrize("hits,expected", [(1, "nfm"), (2, None)])
def test_long_fm_needs_repeated_steady_evidence(monkeypatch, hits, expected):
    audio = 2500 * np.sin(2 * np.pi * 731 * np.arange(MAX_SAMPLES) / RTL_RATE)
    iq = np.exp(2j * np.pi * np.cumsum(audio + VFO) / RTL_RATE).astype(np.complex64)
    votes = iter([True] * hits)
    monkeypatch.setattr(
        signalanalysis, "_steady_keying", lambda *args, **kwargs: next(votes, False)
    )
    assert analyze_signal(iq, RTL_RATE, VFO, 16000).candidate == expected


@pytest.mark.parametrize("tone,expected", [(134.4, "nfm"), (1200, None)])
def test_middle_fsk_can_only_pass_as_a_subaudible_pause(monkeypatch, tone, expected):
    pause = signalanalysis.SignalAnalysis(
        "detected", COUNT, 10, offset_hz=0, bandwidth_hz=1400, snr_db=20
    )
    middle = replace(pause, candidate="fsk")
    speech = replace(pause, candidate="nfm", bandwidth_hz=6000)
    outcomes = iter([pause, pause, pause, middle, speech, speech])
    monkeypatch.setattr(signalanalysis, "analyze_signal", lambda *args, **kwargs: next(outcomes))
    t = np.arange(COUNT) / RATE
    phase = np.cumsum(VFO + 400 * np.sin(2 * np.pi * tone * t)) * (2 * np.pi / RATE)
    iq = np.exp(1j * phase).astype(np.complex64)
    assert signalanalysis.analyze_sequence([iq] * 4, RATE, VFO, SPAN).candidate == expected
