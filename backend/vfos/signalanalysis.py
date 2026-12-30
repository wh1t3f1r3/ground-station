"""Read-only measurements on one contiguous IQ snapshot around a manual VFO."""

from dataclasses import dataclass, replace
from itertools import islice
from math import isfinite, log10

import numpy as np
from scipy.signal import resample, welch

from common.iqsamples import require_complex64
from constants.modulations import ModulationType
from vfos.chirps import chirp_parameters
from vfos.keying import keyed_carrier
from vfos.waveforms import bell202, coherent_fsk, offset_qpsk, pulse_shaped_psk, shaped_fsk

MAX_SAMPLES = 1_048_576
MIN_SAMPLES = 32768


@dataclass(frozen=True)
class SignalAnalysis:
    status: str
    samples: int
    resolution_hz: float
    peak_above_noise_db: float | None = None
    offset_hz: float | None = None
    bandwidth_hz: float | None = None
    snr_db: float | None = None
    candidate: str | None = None
    baud_rate: float | None = None
    deviation_hz: float | None = None
    agreeing_windows: int | None = None
    spreading_factor: int | None = None
    chirp_bandwidth_hz: int | None = None
    sideband_hint: str | None = None
    snapshot_index: int = 0
    supporting_snapshots: int | None = None
    digital_timing: bool = False


@dataclass(frozen=True)
class _Hint:
    mode: str
    baud: float | None = None
    deviation: float | None = None
    pilot: bool = False


def _symbol_clock(edges, sample_rate, bandwidth):
    """Find the repetition rate of transitions, including clocks between FFT bins."""
    # Random payloads skip symbol boundaries, but transitions that do occur
    # share a clock. A long run of the same symbol is insufficient evidence.
    n = len(edges)
    total = edges.sum()
    if total <= 0:
        return None
    window = np.hanning(n)
    spectrum = np.abs(np.fft.rfft((edges - edges.mean()) * window, 4 * n))
    step = sample_rate / (4 * n)
    first = 4 * 24
    last = int(min(bandwidth, sample_rate / 4) / step)
    if last <= first:
        return None
    band = spectrum[first:last]
    peak = float(band.max())
    if peak < max(8 * np.median(band), 0.12 * total):
        return None
    # The lowest strong line avoids reporting a harmonic as the symbol rate.
    maxima = (band[1:-1] > band[:-2]) & (band[1:-1] >= band[2:])
    strong = np.flatnonzero(maxima & (band[1:-1] >= 0.7 * peak))
    if not len(strong):
        return None
    return float((first + 1 + strong[0]) * step)


def _persistent_clock(energy, sample_rate, bandwidth):
    """A symbol clock keeps its phase through the entire window."""
    clock = _symbol_clock(energy, sample_rate, bandwidth)
    if not clock:
        return False
    # Speech can have a strong pitch for part of a word. Look for repeated
    # transitions at the same point in the cycle in four separate blocks.
    length = len(energy) // 4 * 4
    phasor = np.exp(-2j * np.pi * clock * np.arange(length) / sample_rate)
    rows = energy[:length].reshape(4, -1)
    lines = ((rows - rows.mean(axis=1, keepdims=True)) * phasor.reshape(4, -1)).sum(axis=1)
    aligned = np.real(lines * np.exp(-1j * np.angle(lines.sum())))
    return bool(np.all(aligned > 0.15 * rows.sum(axis=1)))


# An explicit veto must survive filtering, speech recovery and later snapshots.
_DIGITAL = _Hint("digital_timing")


def _level_variation(audio):
    """Relative variation of the discriminator swing across sixteen blocks."""
    levels = audio[: len(audio) // 16 * 16].reshape(16, -1).std(axis=1)
    return levels.std() / max(levels.mean(), 1e-12)


def _clocked_burst(channel, rate):
    """Check short discriminator blocks for a 4800-symbol/s eye pattern."""
    # A Nyquist-shaped signal may have little clock energy in its variance,
    # while the fourth moment still changes between symbols and transitions.
    lag = max(1, round(rate / 15000))
    audio = np.angle(channel[lag:] * channel[:-lag].conj()) * rate / (2 * np.pi * lag)
    if len(audio) < rate * 0.08:
        return False
    # Eight phase bins resolve transitions on a 4800 Hz clock. Audio
    # FSK at 2400 baud can exhibit the same second harmonic.
    step = rate / (8 * 4800)
    samples = np.interp(np.arange(0, len(audio), step), np.arange(len(audio)), audio)
    # Slide by 20 ms to fit an 80 ms observation inside a 100 ms
    # burst contained in this window. Compare both halves independently.
    size = 384 * 8
    for start in range(0, len(samples) - size + 1, size // 4):
        block = samples[start : start + size]
        levels = block.reshape(8, -1).std(axis=1)
        if levels.mean() < 500 or levels.std() > 0.12 * levels.mean():
            continue
        centered = block - block.mean()
        folded = centered.reshape(2, -1, 8)
        power = folded**2
        mean_power = power.mean(axis=1)
        kurtosis = (power**2).mean(axis=1) / np.maximum(mean_power**2, 1e-12)
        phase = kurtosis.mean(axis=0).argmin()
        eye = np.all(kurtosis[:, phase] < 2.15) and np.all(
            kurtosis[:, (phase + 4) % 8] - kurtosis[:, phase] > 0.30
        )
        # Some pulse shapes have a clear swing in power instead. Its
        # maximum and minimum must keep the same timing in both halves.
        peak = mean_power.mean(axis=0).argmax()
        if not eye and not np.all(mean_power[:, peak] > 1.32 * mean_power[:, (peak + 4) % 8]):
            continue
        # Limited speech and musical notes can imitate a clock, but their
        # waveforms stay correlated over several symbol intervals.
        energy = centered @ centered
        # Strong anticorrelation between successive symbols is common
        # in band-limited speech. Audio FSK can also alternate signs, but
        # its 2400 baud tone boundaries have a common zero crossing.
        if centered[8:] @ centered[:-8] < -0.25 * energy:
            phase_power = (centered.reshape(2, -1, 16) ** 2).mean(axis=1)
            null = phase_power.mean(axis=0).argmin()
            if np.any(phase_power[:, null] > 0.5 * phase_power.mean(axis=1)):
                continue
        if any(abs(centered[lag:] @ centered[:-lag]) > 0.24 * energy for lag in (16, 32, 48, 64)):
            continue
        spectrum = np.abs(np.fft.rfft(centered * np.hanning(size))) ** 2
        # Most power should lie below 3.2 kHz at the 38.4 kHz analysis rate.
        if spectrum[: size // 12].sum() < 0.55 * spectrum.sum():
            continue
        if np.partition(spectrum, -12)[-12:].sum() < 0.5 * spectrum.sum():
            return True
    return False


def _transition_clock(channel, rate, bandwidth):
    """Find weak symbol timing in the discriminator even with rounded transitions."""
    lag = max(1, int(0.35 * rate / bandwidth))
    phase = np.angle(channel[lag:] * channel[:-lag].conj())
    width = min(2 * lag + 1, 15)
    audio = np.convolve(phase, np.ones(width) / width, "valid")
    if len(audio) < 8 * lag + 128:
        return None
    # A single audio tone or two-tone FM produces sum and difference lines.
    # Exempt two local peaks, not an arbitrary set of harmonics of a payload.
    power = np.abs(np.fft.rfft((audio - audio.mean()) * np.hanning(len(audio)))) ** 2
    # Sustained musical notes can mimic a clock in one window. Measure
    # concentration across a fixed 75 Hz worth of bins at any resolution.
    bins = min(len(power), max(1, round(75 * len(audio) / rate)))
    tonal = np.partition(power, -bins)[-bins:].sum() > 0.5 * power.sum()
    if bandwidth >= 3500:
        # A subaudible squelch tone is not a third voice-band tone.
        power[: round(300 * len(audio) / rate)] = 0
    total = power.sum()
    peaks = []
    for _ in range(2):
        peak = int(power.argmax())
        peaks.append((peak, power[peak]))
        power[max(0, peak - 2) : peak + 3] = 0
    # A short repeating payload can reduce to a fundamental and its octave.
    # A faint second harmonic is also common in distorted analog tones.
    # Require a substantial second peak before withdrawing the exemption.
    (first, _), (second, second_power) = peaks
    octave = abs(max(first, second) - 2 * min(first, second)) <= 2 and second_power > 0.01 * total
    if not octave and power.sum() <= 0.12 * total and power.max() < 0.001 * total:
        return None

    # Voice can carry a persistent sampling line too. Measure the variation
    # of the smoothed discriminator rather than noisy single-sample phase.
    variation = _level_variation(audio)
    if audio.std() * rate / (2 * np.pi * lag) < 250:
        return None
    ceiling = 1.5 * bandwidth
    if variation > 0.16:
        # Bursts separated by carrier have a quiet floor and a nearly
        # constant level while active. Ignore blocks straddling their edges.
        chunks = audio[: len(audio) // 32 * 32].reshape(32, -1).std(axis=1)
        top = np.percentile(chunks, 90)
        active = chunks[chunks > 0.65 * top]
        if len(active) < 6 or np.median(active) < 4 * chunks.min() or active.std() > 0.10 * top:
            if variation > 0.20:
                return None
            # Speech can carry a coherent sampling line above the occupied
            # width. Only extend the search for steady or gated signals.
            ceiling = bandwidth
    weak = None
    for distance in (2 * lag, 4 * lag, lag):
        energy = (audio[distance:] - audio[:-distance]) ** 2
        energy = np.minimum(energy, np.percentile(energy, 99))
        n = len(energy) // 8 * 8
        centered = energy[:n] - energy[:n].mean()
        spectrum = np.abs(np.fft.rfft(centered * np.hanning(n), 4 * n))
        step = rate / (4 * n)
        # Slow FSK can occupy less than 3 kHz with a sub-kHz clock.
        minimum = 0.25 * bandwidth if bandwidth < 3500 else max(1000, 0.3 * bandwidth)
        low = int(minimum / step)
        high = int(min(ceiling, rate * 0.45) / step)
        if high <= low:
            continue
        radius = max(16, int(400 / step))
        # Low-index FSK can have a clock above its measured occupied width.
        # Search this region separately so stronger audio peaks cannot hide it.
        split = min(high, max(low, int(bandwidth / step)))
        # Interference can outrank the clock. Test distinct local maxima,
        # excluding the adjacent bins belonging to the same spectral peak.
        for start, stop in ((low, split), (split, high)):
            if stop - start < 3:
                continue
            band = spectrum[start:stop].copy()
            for _ in range(3):
                index = int(band.argmax())
                peak = start + index
                band[max(0, index - 6) : index + 7] = 0
                floor = np.median(spectrum[max(0, peak - radius) : peak + radius + 1])
                if spectrum[peak] <= 3.5 * floor:
                    continue
                # Phase agreement across blocks rejects a fleeting speech harmonic.
                phase = np.exp(-2j * np.pi * peak * np.arange(n) / (4 * n))
                lines = (centered * phase).reshape(8, -1).sum(axis=1)
                coherence = abs(lines.sum()) / max(np.abs(lines).sum(), 1e-20)
                if coherence > 0.9 and spectrum[peak] > 5 * floor:
                    return peak * step, variation < 0.12 and not tonal
                if start == split and coherence > 0.8 and weak is None:
                    weak = (peak * step, False)
    return weak


def _frequency_hint(channel, sample_rate, bandwidth, span):
    # Measure phase across a fraction of an occupied-band cycle to suppress
    # sample noise without wrapping either tone. Require repeated transitions.
    lag = max(1, int(0.35 * sample_rate / bandwidth))
    phase_step = np.angle(channel[lag:] * channel[:-lag].conj())
    frequencies = phase_step * sample_rate / (2 * np.pi * lag)
    # Average nearby frequency estimates within a small fraction of a symbol.
    smooth = min(lag * 2 + 1, 15)
    raw = frequencies
    frequencies = np.convolve(frequencies, np.ones(smooth) / smooth, mode="valid")
    lower, upper = np.percentile(frequencies, [25, 75])
    separation = upper - lower
    if 3500 <= bandwidth <= 18000:
        match = bell202(frequencies, sample_rate)
        if match is None:
            return _DIGITAL
        if match:
            return _Hint(ModulationType.AFSK, 1200.0)
    if 3500 <= bandwidth <= 18000 and _level_variation(frequencies) > 0.20:
        # A short Bell packet between pauses may not fill the timing test.
        # Withhold analog FM on a partial match without claiming a decoder.
        size = round(sample_rate * 0.05)
        for start in range(0, len(frequencies) - size + 1, max(1, size // 2)):
            if bell202(frequencies[start : start + size], sample_rate) is not False:
                return _DIGITAL
    # Four distinct, regularly spaced levels can pass the smooth FM
    # checks below. Require a transition clock before vetoing analog FM.
    levels = np.percentile(frequencies, [12.5, 37.5, 62.5, 87.5])
    spacing = np.diff(levels)
    if spacing.min() > 0.65 * spacing.max():
        distances = np.min(np.abs(frequencies[:, None] - levels), axis=1)
        if np.mean(distances < 0.18 * spacing.mean()) > 0.6:
            energy = (raw[lag:] - raw[:-lag]) ** 2
            if _symbol_clock(energy, sample_rate, bandwidth):
                return _DIGITAL
    if separation > 0.25 * bandwidth and lower < 0 < upper:
        distance = np.minimum(np.abs(frequencies - lower), np.abs(frequencies - upper))
        stable = distance < 0.1 * separation
        states = frequencies[stable] > (lower + upper) / 2
        if np.mean(stable) > 0.4 and np.count_nonzero(np.diff(states)) >= 6:
            edges = np.abs(frequencies[smooth:] - frequencies[:-smooth])
            clock = _symbol_clock(edges, sample_rate, bandwidth)
            if clock is None and np.mean(stable) < 0.78:
                # Smoothing can erase a shaped transition. Look for a clock
                # in the energy of the unsmoothed frequency changes as well.
                interval = max(1, round(0.75 * lag))
                energy = (raw[interval:] - raw[:-interval]) ** 2
                clock = _symbol_clock(energy, sample_rate, bandwidth * 1.2)
                if clock:
                    # Slow transitions bias the quartiles towards zero.
                    lo, hi = np.percentile(raw, [15, 85])
                    separation = hi - lo
            if clock is not None or np.mean(stable) > 0.78:
                deviation = float(separation / 2)
                # A narrow channel filter rounds fast edges on its own.
                subtype = None
                if clock and span >= 3.9 * clock:
                    subtype = shaped_fsk(channel, sample_rate, clock, deviation)
                return _Hint(subtype or ModulationType.FSK, clock, deviation)
            return None

    # Repeated sawtooth sweeps can occupy the same bandwidth as audio FM.
    # Average over a few phase measurements before checking slope direction
    # so that small noise fluctuations do not look like changes of direction.
    block = max(1, int(2 * sample_rate / bandwidth))
    count = len(frequencies) // block
    if count < 12:
        return None
    trend = frequencies[: count * block].reshape(count, block).mean(axis=1)
    rising = np.mean(np.diff(trend) > 0)
    if not 0.25 < rising < 0.75:
        return None

    # The measured swing depends on the programme material. Do not infer
    # transmitter limits or stereo support from a short slice of audio.
    low, high = np.percentile(frequencies, [0.5, 99.5])
    swing = float((high - low) / 2)
    excursions = trend[np.abs(trend - (high + low) / 2) > 0.25 * swing]
    if np.count_nonzero(np.diff(excursions > (high + low) / 2)) < 6:
        return None
    if swing < 0.15 * bandwidth or swing > 0.75 * bandwidth:
        return None
    if bandwidth <= 25000 and 500 <= swing <= 7500:
        # Pulse shaping can blur four FSK levels into a continuous histogram.
        # Their transitions still share a symbol clock. A few audio tones can
        # also produce a clock harmonic, so exempt narrow spectral lines.
        # A difference over exactly one symbol can cancel the timing line.
        for interval in (2 * lag, 4 * lag):
            changes = frequencies[interval:] - frequencies[:-interval]
            if not _persistent_clock(changes**2, sample_rate, bandwidth):
                continue
            audio = frequencies - frequencies.mean()
            power = np.abs(np.fft.rfft(audio * np.hanning(len(audio)))) ** 2
            if np.partition(power, -12)[-12:].sum() < 0.7 * power.sum():
                # A periodic component riding on changing speech is ambiguous.
                # Only stable transitions can rule out the later speech check.
                return _DIGITAL if _level_variation(audio) < 0.12 else None
            break
        return _Hint("nfm", deviation=swing)
    if bandwidth >= 50000 and swing >= 15000:
        return _Hint("wfm", deviation=swing)
    return None


def _am_envelope(channel, spectrum):
    """Check that modulation is mainly in phase with the carrier."""
    segments, bins = spectrum.shape
    length = bins // 4
    rows = channel[: segments * length].reshape(segments, length)
    # Remove each segment's carrier, then refine the FFT estimate from
    # the phase difference between halves to suppress residual rotation.
    t = np.arange(length)
    base = rows * np.exp(-2j * np.pi * spectrum.argmax(axis=1)[:, None] * t / bins)
    half = length // 2
    change = base[:, -half:].mean(axis=1) * base[:, :half].mean(axis=1).conj()
    base *= np.exp(-1j * np.angle(change)[:, None] * t / (length - half))
    aligned = base * base.mean(axis=1)[:, None].conj()
    # A second unmodulated carrier rotates equally through both axes.
    return np.median(aligned.real.var(axis=1) - 2 * aligned.imag.var(axis=1)) > 0


def _stereo_pilot(channel, sample_rate):
    """Require a narrow 19 kHz line in the FM discriminator output."""
    audio = np.angle(channel[1:] * channel[:-1].conj()) * sample_rate / (2 * np.pi)
    if len(audio) < 0.01 * sample_rate:
        return False
    window = np.hanning(len(audio))
    spectrum = np.abs(np.fft.rfft(audio * window)) * 2 / window.sum()
    centre = round(19000 * len(audio) / sample_rate)
    radius = round(1500 * len(audio) / sample_rate)
    floor = np.median(spectrum[centre - radius : centre + radius + 1])
    pilot = spectrum[centre]
    return 2500 < pilot < 11000 and pilot > 10 * floor


def _candidate(channel, sample_rate, bandwidth, span):
    """Conservative first-pass hints for an isolated signal, never decoder settings."""
    if not np.any(channel):
        return None

    # Squaring removes BPSK sign changes. QPSK needs the fourth power.
    # Look for a coherent line near the estimated carrier, allowing residual offset.
    n = len(channel)
    # Interpolate between bins so a half-bin offset does not hide a coherent line.
    # A slow frequency drift spreads a fourth-power line over multiple
    # bins in long observations. Check short coherent intervals instead.
    segments = min(16, max(1, int(n / (0.06 * sample_rate))))
    length = n // segments
    frequencies = np.fft.fftfreq(4 * length, 1 / sample_rate)
    envelope = np.abs(channel)
    spread = np.std(envelope) / np.mean(envelope)
    phase = channel / np.maximum(envelope, np.mean(envelope) * 0.1)
    for order in (1, 2, 4):
        rows = phase[: length * segments].reshape(segments, length)
        spectrum = np.abs(np.fft.fft(rows**order, 4 * length, axis=1)) / length
        peaks = spectrum[:, np.abs(frequencies) <= order * bandwidth * 0.1].max(axis=1)
        line = np.median(peaks)
        if 0.13 < spread < 0.55 and order > 1 and line > 0.18:
            shaped = pulse_shaped_psk(channel, sample_rate, bandwidth, order)
            if shaped:
                return _Hint(*shaped)
        if line < 0.58:
            continue
        if order == 1:
            # Reject deep keying and phase modulation with a residual carrier.
            if (
                line > 0.85
                and 0.15 < spread < 0.55
                and np.percentile(envelope, 5) > 0.1 * np.mean(envelope)
                and _am_envelope(channel, spectrum)
            ):
                return _Hint(ModulationType.AM)
            break
        if spread < 0.35:
            # Beating carriers create envelope dips and a false symbol
            # clock. Require energy beyond the two strongest spectral lines.
            power = np.abs(np.fft.fft(channel)) ** 2
            if np.partition(power, -12)[-12:].sum() > 0.70 * power.sum():
                return None
            mode = ModulationType.BPSK if order == 2 else ModulationType.QPSK
            # Phase transitions cause envelope dips after channel filtering.
            edges = np.maximum(np.median(envelope) - envelope, 0)
            clock = _symbol_clock(edges, sample_rate, bandwidth)
            if mode == ModulationType.QPSK and offset_qpsk(channel, sample_rate, clock):
                return _Hint("oqpsk", clock / 2)
            return _Hint(mode, clock)
        return None
    if spread < 0.20:
        coherent = coherent_fsk(channel, sample_rate, bandwidth, span)
        if coherent is not None:
            return _Hint(*coherent)
    # Multipath can disturb the envelope of an otherwise clear FM station.
    # Keep the normal swing and transition checks even with pilot evidence.
    pilot = 50000 <= bandwidth <= 220000 and spread < 0.22 and _stereo_pilot(channel, sample_rate)
    if spread < 0.12 or pilot:
        hint = _frequency_hint(channel, sample_rate, bandwidth, span)
        if pilot and hint and hint.mode == "wfm":
            return _Hint("wfm", deviation=hint.deviation, pilot=True)
        if spread < 0.12:
            return hint
    return None


def _adaptive_nfm(channel, rate, bandwidth, extent, available):
    """Retry an ambiguous window only when filtering can remove excess noise."""
    # Both filters must cover the more distant occupied edge, even when the
    # power centroid is off centre. Never extend beyond the original search.
    if not 3500 <= bandwidth <= 18000 or 1.75 * extent >= available:
        return None
    envelope = np.abs(channel)
    if not 0.12 * envelope.mean() <= envelope.std() < 0.30 * envelope.mean():
        return None
    # A narrow filter can manufacture a smooth discriminator trace. Require
    # FM excursions before filtering, then rerun all competing detectors.
    original = _frequency_hint(channel, rate, bandwidth, 2 * available)
    if original is _DIGITAL:
        return _DIGITAL
    if not original or original.mode != "nfm":
        return None
    spectrum = np.fft.fft(channel)
    bins = np.abs(np.fft.fftfreq(len(channel), 1 / rate))
    for radius in (1.75 * extent, 1.4 * extent):
        spectrum[bins > radius] = 0
        filtered = np.fft.ifft(spectrum)
        hint = _candidate(filtered, rate, bandwidth, 2 * radius)
        if hint is _DIGITAL:
            return _DIGITAL
        if not hint or hint.mode != "nfm":
            return None
    return hint


def _voice_votes(channels, rate, bandwidth, extent, available):
    """Look for changing, voiced audio across separate windows of the same carrier."""
    levels = []
    pitches = []
    votes = 0
    bins = np.abs(np.fft.fftfreq(len(channels[0]), 1 / rate))
    powers = [np.mean(np.abs(channel) ** 2) for channel in channels]
    if min(powers) < 0.1 * max(powers):
        return 0
    for channel in channels:
        # Reject dropouts and competing modulation before measuring pitch.
        spectrum = np.fft.fft(channel)
        filtered = np.fft.ifft(np.where(bins <= 1.5 * extent, spectrum, 0))
        envelope = np.abs(filtered)
        if envelope.std() >= 0.25 * envelope.mean():
            return 0
        audio = np.angle(filtered[1:] * filtered[:-1].conj()) * rate / (2 * np.pi)
        # Measure pitch on 32 ms blocks at 8 kHz. Zero padding keeps the
        # correlation linear so the two ends cannot create a false period.
        samples = resample(np.append(audio, audio[-1]), round(len(channel) * 8000 / rate))
        rows = samples[: len(samples) // 256 * 256].reshape(-1, 256)
        rows -= rows.mean(axis=1, keepdims=True)
        level = rows.std(axis=1)
        levels.extend(level)
        # FM discrimination boosts high-frequency noise. A short symmetric
        # average reduces its effect on pitch without changing the level test.
        smooth = (rows[:, :-2] + 2 * rows[:, 1:-1] + rows[:, 2:]) / 4
        corr = np.fft.irfft(np.abs(np.fft.rfft(smooth, 512)) ** 2)
        # Search for fundamental periods corresponding to about 80–350 Hz.
        # At longer pitch periods fewer samples overlap. Normalize by
        # energy in the overlapping parts so low voices aren't penalized.
        lags = np.arange(23, 101)
        energy = np.cumsum(smooth**2, axis=1)
        overlap = energy[:, -lags - 1] + energy[:, -1:] - energy[:, lags - 1]
        periods = 2 * corr[:, lags] / np.maximum(overlap, 1e-12)
        voiced = (level > 400) & (periods.max(axis=1) > 0.5)
        if voiced.sum() >= 2:
            votes += 1
            pitches.extend(periods[voiced].argmax(axis=1) + 23)
    # A fixed tone or repeating data can be periodic throughout a capture.
    if votes < 2 or len(pitches) < 5:
        return 0
    quiet, loud = np.percentile(levels, [15, 80])
    if loud < 1.45 * quiet or np.ptp(np.percentile(pitches, [10, 90])) < 4:
        return 0
    # A competing label at either adaptive width takes precedence over
    # audio periodicity. Run these extra transforms only for likely speech.
    for channel in channels:
        spectrum = np.fft.fft(channel)
        for radius in (1.75 * extent, 1.4 * extent):
            if radius >= available:
                continue
            filtered = np.fft.ifft(np.where(bins <= radius, spectrum, 0))
            other = _candidate(filtered, rate, bandwidth, 2 * radius)
            if other is _DIGITAL:
                return None
            if other and other.mode != "nfm":
                return 0
    return votes


def analyze_signal(
    samples: np.ndarray,
    sample_rate: float,
    vfo_offset_hz: float,
    span_hz: float,
    *,
    vfo_is_carrier: bool = False,
) -> SignalAnalysis:
    """Analyze the selected channel. Input offset is VFO minus SDR centre, in Hz.

    The caller supplies one continuous block at a single tuning and rate. Reserve
    half a channel either side for noise. Output offset is relative to the VFO.
    """
    if not all(isfinite(x) for x in (sample_rate, vfo_offset_hz, span_hz)):
        raise ValueError("Expected finite frequencies")
    if span_hz <= 0 or abs(vfo_offset_hz) + span_hz > sample_rate / 2:
        raise ValueError("Channel and noise reference must fit in the sampled spectrum")
    if samples.ndim != 1 or len(samples) < MIN_SAMPLES:
        raise ValueError("Need a longer one-dimensional IQ snapshot")
    iq = require_complex64(samples[:MAX_SAMPLES], "signal analysis")
    if not np.isfinite(iq).all():
        raise ValueError("Non-finite IQ samples")

    # Average at least 16 windows. Cap the FFT size for predictable memory use.
    size = min(32768, 1 << ((len(iq) // 16).bit_length() - 1))
    resolution = sample_rate / size
    if span_hz < 64 * resolution:
        raise ValueError("Too few frequency bins, provide more samples or decimate first")

    # RTL receivers can put a large spur at DC even on an empty channel.
    # Remove only the snapshot mean, not the mean of each FFT segment.
    iq = iq.astype(np.complex128)
    iq -= iq.mean()
    freqs, power = welch(iq, fs=sample_rate, nperseg=size, return_onesided=False, detrend=False)
    relative = np.fft.fftshift(freqs) - vfo_offset_hz
    power = np.fft.fftshift(power)
    inside = np.abs(relative) <= span_hz / 2
    reference = (~inside) & (np.abs(relative) < span_hz)
    noise = float(np.median(power[reference]))
    if not power.any():
        return SignalAnalysis("no_signal", len(iq), resolution)
    if noise <= 0:
        return SignalAnalysis("no_noise_reference", len(iq), resolution)

    density = power[inside] / noise
    positions = relative[inside]
    peak = 10 * log10(max(float(density.max()), 1e-30))
    # A spread preamble may have little per-bin contrast. Look for its
    # coherent processing gain before applying the narrow-signal threshold.
    if 7800 <= span_hz < 1000000:
        chirp = chirp_parameters(iq, sample_rate, vfo_offset_hz, span_hz)
        if chirp:
            bw, sf, symbol_rate = chirp
            return SignalAnalysis(
                "detected",
                len(iq),
                resolution,
                peak,
                candidate=ModulationType.LORA,
                spreading_factor=sf,
                chirp_bandwidth_hz=bw,
                baud_rate=symbol_rate,
            )
    if peak < 6:
        return SignalAnalysis("no_signal", len(iq), resolution, peak)
    # Avoid counting thousands of small positive fluctuations as occupied spectrum.
    excess = np.where(density > 2, density - 1, 0)
    cumulative = np.cumsum(excess)
    low, high = np.searchsorted(cumulative, cumulative[-1] * np.array([0.005, 0.995]))
    if low < 2 or high >= len(positions) - 2:
        return SignalAnalysis("clipped", len(iq), resolution, peak)

    occupied = slice(low, high + 1)
    width = int(high - low + 1)
    bandwidth = width * resolution
    offset = float(np.average(positions[occupied], weights=excess[occupied]))
    # Integrate noise across the whole occupied interval, including gaps between tones.
    ratio = float(density[occupied].mean() - 1)
    # Separated weak spurs can clear the peak threshold yet leave mostly
    # noise between them. Avoid reporting their separation as a signal width.
    if ratio < 1:
        return SignalAnalysis("uncertain", len(iq), resolution, peak)
    snr = 10 * log10(ratio)

    # A short FFT window can see just one dot or just silence. Inspect
    # key timing over the entire snapshot before calling a line a carrier.
    if snr >= 12 and bandwidth <= max(600, 4 * resolution):
        tone = float(positions[np.argmax(density)]) + vfo_offset_hz
        keying = keyed_carrier(iq, sample_rate, tone)
        if keying:
            return SignalAnalysis(
                "detected", len(iq), resolution, peak, offset, bandwidth, snr, keying
            )

    if snr < 7 or width <= 4:
        # Compare to the original PSD resolution, before any decimation.
        # A narrow carrier alone does not establish CW keying.
        candidate = "carrier" if snr >= 12 else None
        return SignalAnalysis(
            "detected", len(iq), resolution, peak, offset, bandwidth, snr, candidate
        )

    # Asymmetry has meaning only relative to a known suppressed carrier.
    # A sideband hint is advisory and never overrides another recognized mode.
    sideband = None
    if vfo_is_carrier and span_hz >= 7000 and 1000 <= bandwidth <= 3300 and snr >= 12:
        for sign, name in ((1, "usb"), (-1, "lsb")):
            voice = (sign * positions >= 150) & (sign * positions <= 3500)
            if (
                excess[voice].sum() > 0.98 * excess.sum()
                and np.count_nonzero(excess[voice] > 0.02 * excess.max()) >= 24
            ):
                sideband = name

    # Isolate only the chosen channel for the phase and envelope tests.
    # At RTL-SDR rates a narrow signal can have only a few symbols in
    # one FFT. Observe longer, then decimate after rejecting other channels.
    factor = min(len(iq) // (3 * size), int(sample_rate / (3 * span_hz)), 16)
    factor = max(1, factor)
    length = size * factor
    t = np.arange(length) / sample_rate
    mixer = np.exp(-2j * np.pi * (vfo_offset_hz + offset) * t)
    bins = np.fft.fftfreq(length, 1 / sample_rate) + offset
    extent = max(offset - positions[low], positions[high] - offset) + resolution / 2
    # A short burst or a changing channel should not get a mode from a single window.
    hints: list[_Hint] = []
    quiet_carriers = 0
    clocks: list[float] = []
    voice_channels: list[np.ndarray] = []
    available = span_hz / 2 - abs(offset)
    check_voice = (
        snr >= 12
        and not sideband
        and 3500 <= bandwidth <= 14000
        and 1.5 * extent < available
        and length >= 0.16 * sample_rate
    )
    fsk_modes = {ModulationType.FSK, ModulationType.GFSK, ModulationType.GMSK}
    for start in (0, (len(iq) - length) // 2, len(iq) - length):
        spectrum = np.fft.fft(iq[start : start + length] * mixer)
        spectrum[np.abs(bins) > span_hz / 2] = 0
        channel = np.fft.ifft(spectrum)[::factor]
        hint = _candidate(channel, sample_rate / factor, bandwidth, span_hz)
        if hint is None and snr >= 12 and not sideband:
            hint = _adaptive_nfm(channel, sample_rate / factor, bandwidth, extent, available)
        if (hint is None or hint.mode == "nfm") and 3500 <= bandwidth <= 16000 and snr >= 12:
            if _clocked_burst(channel, sample_rate / factor):
                hint = _DIGITAL
        if hint is _DIGITAL:
            return SignalAnalysis(
                "detected", len(iq), resolution, peak, offset, bandwidth, snr, digital_timing=True
            )
        # Pilot harmonics can look like symbol clocks even in windows
        # too noisy to support a WFM hint. A pilot alone cannot vote WFM.
        pilot = (
            hint.pilot
            if hint
            else (50000 <= bandwidth <= 220000 and _stereo_pilot(channel, sample_rate / factor))
        )
        if bandwidth >= 1200 and not pilot and (hint is None or hint.mode in ("nfm", "wfm")):
            timing = _transition_clock(channel, sample_rate / factor, bandwidth)
            if timing:
                # A steady data block inside speech may occur in only one window.
                clock, steady = timing
                if steady or any(
                    abs(clock - c) < max(0.001 * c, 0.5 * sample_rate / length) for c in clocks
                ):
                    return SignalAnalysis(
                        "detected",
                        len(iq),
                        resolution,
                        peak,
                        offset,
                        bandwidth,
                        snr,
                        digital_timing=True,
                    )
                clocks.append(clock)
        if check_voice:
            voice_channels.append(channel)
        # A speech pause leaves a coherent carrier near the same centre.
        # Missing samples, noise and other modulations cannot vote for FM.
        if hint is None and bandwidth <= 25000:
            local_power = np.abs(np.fft.fft(channel)) ** 2
            # Subaudible squelch tones and codes add close-in FM sidebands.
            near = np.abs(np.fft.fftfreq(size, factor / sample_rate)) <= max(750, resolution * 2)
            if local_power[near].sum() > 0.9 * local_power.sum():
                quiet_carriers += 1
                continue
        if hint is None and check_voice:
            continue
        if hint is None or (
            hints and hint.mode != hints[0].mode and not {hint.mode, hints[0].mode} <= fsk_modes
        ):
            return SignalAnalysis(
                "detected",
                len(iq),
                resolution,
                peak,
                offset,
                bandwidth,
                snr,
                sideband_hint=sideband if not hints else None,
            )
        hints.append(hint)

    # Short raw snapshots can make shaped FSK resemble voice. Keep any
    # timing veto above, but withhold NFM below 240 ms of observation.
    if len(iq) < 0.24 * sample_rate and hints and hints[0].mode == "nfm":
        return SignalAnalysis("detected", len(iq), resolution, peak, offset, bandwidth, snr)

    if len(hints) + quiet_carriers < 3:
        votes = 0
        if all(h.mode == "nfm" for h in hints):
            votes = _voice_votes(voice_channels, sample_rate / factor, bandwidth, extent, available)
            if votes is None:
                return SignalAnalysis(
                    "detected",
                    len(iq),
                    resolution,
                    peak,
                    offset,
                    bandwidth,
                    snr,
                    digital_timing=True,
                )
            # With less margin above noise, require speech in all three windows.
            if snr < 15 and votes < 3:
                votes = 0
        return SignalAnalysis(
            "detected",
            len(iq),
            resolution,
            peak,
            offset,
            bandwidth,
            snr,
            "nfm" if votes else None,
            agreeing_windows=votes or None,
        )

    if quiet_carriers:
        candidate = "nfm" if snr >= 12 and len(hints) == 2 and hints[0].mode == "nfm" else None
        return SignalAnalysis(
            "detected",
            len(iq),
            resolution,
            peak,
            offset,
            bandwidth,
            snr,
            candidate,
            agreeing_windows=2 if candidate else None,
        )

    # A mode can be clear even when there is too little timing evidence.
    baud = _consistent([h.baud for h in hints], 0.04)
    deviation = _consistent([h.deviation for h in hints], 0.25)
    mode = hints[0].mode
    if mode in fsk_modes and (len({h.mode for h in hints}) > 1 or not baud or not deviation):
        mode = ModulationType.FSK
    if snr < 12:
        if snr >= 10 and mode == "wfm" and all(h.pilot for h in hints):
            # Noise inflates discriminator excursions even with a clear pilot.
            deviation = None
        elif baud is None or mode not in ("bpsk", "qpsk", "oqpsk", "afsk"):
            return SignalAnalysis("detected", len(iq), resolution, peak, offset, bandwidth, snr)
    return SignalAnalysis(
        "detected",
        len(iq),
        resolution,
        peak,
        offset,
        bandwidth,
        snr,
        mode,
        baud,
        deviation,
        agreeing_windows=len(hints),
    )


def analyze_sequence(snapshots, sample_rate, vfo_offset_hz, span_hz, *, vfo_is_carrier=False):
    """Retry a possible speech pause on consecutive blocks at one unchanged tuning."""
    first = None
    confirmations = 0
    for index, samples in enumerate(islice(snapshots, 5)):
        result = analyze_signal(
            samples, sample_rate, vfo_offset_hz, span_hz, vfo_is_carrier=vfo_is_carrier
        )
        if first is None:
            first = result
            if result.candidate not in (None, "carrier"):
                return first
        # Don't carry evidence across lost signals, station changes or a
        # conflicting classification. Quiet carriers never vote for FM.
        if (
            result.status != "detected"
            or result.digital_timing
            or result.sideband_hint
            or result.candidate not in (None, "carrier", "nfm")
            or result.snr_db is None
            or result.snr_db < 12
            or result.bandwidth_hz is None
            or result.bandwidth_hz > 25000
            or result.offset_hz is None
            or first.offset_hz is None
            or abs(result.offset_hz - first.offset_hz) > 500
        ):
            return first
        if result.candidate == "nfm":
            confirmations += 1
            if confirmations == 2:
                # Keep every measurement tied to the confirming snapshot.
                return replace(result, snapshot_index=index, supporting_snapshots=confirmations)
    if first is None:
        raise ValueError("Need at least one IQ snapshot")
    return first


def _consistent(values, tolerance):
    if None in values:
        return None
    middle = float(np.median(values))
    if max(values) - min(values) > tolerance * middle:
        return None
    return middle
