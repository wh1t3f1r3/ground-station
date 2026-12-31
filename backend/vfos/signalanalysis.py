"""Read-only measurements on one contiguous IQ snapshot around a manual VFO."""

from dataclasses import dataclass, replace
from itertools import islice
from math import isfinite, log10

import numpy as np
from scipy.fft import next_fast_len
from scipy.ndimage import uniform_filter1d
from scipy.signal import firwin, resample, welch

from common.iqsamples import require_complex64
from constants.modulations import ModulationType
from vfos.chirps import chirp_parameters
from vfos.keying import carrier_evidence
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
    ambiguous_fm: bool = False


@dataclass(frozen=True)
class _Hint:
    mode: str
    baud: float | None = None
    deviation: float | None = None
    pilot: bool = False
    harmonic: int = 1
    transition_width: float = 0.0


def _symbol_clock(edges, sample_rate, bandwidth, *, min_depth=0.12):
    """Find the repetition rate of transitions, including clocks between FFT bins."""
    # Random payloads skip symbol boundaries, but transitions that do occur
    # share a clock. A long run of the same symbol is insufficient evidence.
    n = len(edges)
    total = edges.sum()
    if total <= 0:
        return None
    window = np.hanning(n)
    fft_size = next_fast_len(4 * n, real=True)
    spectrum = np.abs(np.fft.rfft((edges - edges.mean()) * window, fft_size))
    step = sample_rate / fft_size
    first = round(24 * fft_size / n)
    last = int(min(bandwidth, sample_rate / 4) / step)
    if last <= first:
        return None
    band = spectrum[first:last]
    peak = float(band.max())
    if peak < max(8 * np.median(band), min_depth * total):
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
    rows = energy[:length].reshape(4, -1)
    centered = rows - rows.mean(axis=1, keepdims=True)

    # In the speech pitch range, padding can shift a changing harmonic
    # onto a coherent bin. Confirm on the original quarter-bin grid.
    # Evaluate only the two neighboring bins, avoiding a second large FFT.
    n = len(energy)
    if clock < 350 and next_fast_len(4 * n, real=True) != 4 * n:
        step = sample_rate / (4 * n)
        lower = int(clock / step) * step
        windowed = (energy - energy.mean()) * np.hanning(n)
        phase = -2j * np.pi * np.arange(n) / sample_rate
        clock = max((lower, lower + step), key=lambda f: abs(windowed @ np.exp(f * phase)))

    phasor = np.exp(-2j * np.pi * clock * np.arange(length) / sample_rate)
    lines = (centered * phasor.reshape(4, -1)).sum(axis=1)
    projection = np.real(lines * np.exp(-1j * np.angle(lines.sum())))
    return bool(np.all(projection > 0.15 * rows.sum(axis=1)))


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


def _steady_keying(channel, rate, *, pitch_limit=0.35):
    """Look for sustained, noise-like FM with bounded symbol excursions."""
    # A short data burst may have too few transitions to resolve a baud
    # clock. Integrate phase over a fraction of a voice-band cycle to
    # suppress discriminator noise without wrapping normal NFM levels.
    lag = max(1, round(rate / 6000))
    phase = np.angle(channel[lag:] * channel[:-lag].conj())
    # Loud speech can exceed the lagged discriminator's Nyquist limit.
    # Sum short increments instead of treating wraps as digital edges.
    if lag > 1 and np.mean(abs(phase) > 0.9 * np.pi) > 0.01:
        steps = np.angle(channel[1:] * channel[:-1].conj())
        path = np.cumsum(np.r_[0.0, steps], dtype=float)
        phase = path[lag:] - path[:-lag]
    audio = phase - phase.mean()
    power = audio**2
    mean = power.mean()
    if mean <= 0:
        return False
    variation = _level_variation(audio)
    # Short windows can have just a few symbols per level estimate.
    # Combine adjacent blocks before judging slow, narrow data.
    if variation > 0.16:
        levels = audio[: len(audio) // 8 * 8].reshape(8, -1).std(axis=1)
        if levels.std() > 0.16 * levels.mean():
            return False
    # Rounded symbol levels have lower kurtosis than typical speech.
    # A steady tone also does, so require a diffuse spectrum as well.
    if np.mean(power**2) > 2.25 * mean**2:
        return False
    size = next_fast_len(len(audio))
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio)), size)) ** 2
    total = spectrum.sum()
    # A low-rate four-level signal has fewer occupied bins and larger
    # fluctuations per bin. Only relax the limits for a narrow baseband.
    narrow = spectrum[: round(800 * size / rate)].sum() > 0.85 * total
    if not narrow and variation > 0.16:
        return False
    if spectrum.max() >= (0.12 if narrow else 0.065) * total:
        return False
    # Hard limiting also lowers the kurtosis of high-passed speech.
    # Require broadband energy below the speech passband, discounting
    # one narrow line such as a subaudible squelch tone.
    step = rate / size
    low = spectrum[max(1, round(20 / step)) : round(250 / step)].copy()
    if not len(low):
        return False
    peak = int(low.argmax())
    low[max(0, peak - 2) : peak + 3] = 0
    if low.sum() <= 0.03 * total:
        return False
    # Clipped low-frequency audio can still have a strong pitch. Check
    # correlation beyond a few symbols, where random data decorrelates.
    corr = np.fft.irfft(spectrum, size)
    pitch = corr[round(rate / 350) : round(rate / 80)]
    return np.max(np.abs(pitch)) < pitch_limit * corr[0]


def _transition_clock(channel, rate, bandwidth, previous=(), ambiguous_tones=None):
    """Find weak symbol timing in the discriminator even with rounded transitions."""
    lag = max(1, int(0.35 * rate / bandwidth))
    phase = np.angle(channel[lag:] * channel[:-lag].conj())
    width = min(2 * lag + 1, 15)
    audio = np.convolve(phase, np.ones(width) / width, "valid")
    if len(audio) < 8 * lag + 128:
        return None
    # A single audio tone or two-tone FM produces sum and difference lines.
    # Exempt two local peaks, not an arbitrary set of harmonics of a payload.
    audio_fft = next_fast_len(len(audio), real=True)
    power = np.abs(np.fft.rfft((audio - audio.mean()) * np.hanning(len(audio)), audio_fft)) ** 2
    # Sustained musical notes can mimic a clock in one window. Measure
    # concentration across a fixed 75 Hz worth of bins at any resolution.
    bins = min(len(power), max(1, round(75 * audio_fft / rate)))
    tonal = np.partition(power, -bins)[-bins:].sum() > 0.5 * power.sum()
    if bandwidth >= 3500:
        # A subaudible squelch tone is not a third voice-band tone.
        power[: round(300 * audio_fft / rate)] = 0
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
        # A three-symbol cycle at 2400 or 4800 baud can reduce to a
        # single sinusoid after pulse shaping. Record the ambiguity, not
        # a clock veto. A genuine audio tone is indistinguishable here.
        if ambiguous_tones is not None and second_power < 0.001 * total:
            step = rate / audio_fft
            for baud in (2400, 4800):
                if abs(first * step - baud / 3) <= min(step, 10):
                    ambiguous_tones.append(baud)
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
        # Differencing leaves awkward FFT lengths. Keep phase and
        # frequency estimates on exactly the same padded grid.
        fft_size = next_fast_len(4 * n, real=True)
        spectrum = np.abs(np.fft.rfft(centered * np.hanning(n), fft_size))
        step = rate / fft_size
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
            strongest = None
            for _ in range(3):
                index = int(band.argmax())
                peak = start + index
                band[max(0, index - 6) : index + 7] = 0
                floor = np.median(spectrum[max(0, peak - radius) : peak + radius + 1])
                if spectrum[peak] <= 3.5 * floor:
                    continue
                # Phase agreement across blocks rejects a fleeting speech harmonic.
                phase = np.exp(-2j * np.pi * peak * np.arange(n) / fft_size)
                lines = (centered * phase).reshape(8, -1).sum(axis=1)
                coherence = abs(lines.sum()) / max(np.abs(lines).sum(), 1e-20)
                if coherence > 0.9 and spectrum[peak] > 5 * floor:
                    if not tonal or not previous or variation >= 0.12:
                        return peak * step, variation < 0.12 and not tonal
                    # Repeating data can swap the order of its strongest
                    # harmonics between windows. Prefer a recurring peak
                    # within half an unpadded bin, after the same tests.
                    if any(abs(peak * step - c) < 2 * step for c in previous):
                        return peak * step, False
                    if strongest is None:
                        strongest = peak * step
                if start == split and coherence > 0.8 and weak is None:
                    weak = (peak * step, False)
            if strongest is not None:
                return strongest, False
    return weak


def _harmonic_hum(audio, rate):
    """Identify low-frequency hum masquerading as two FSK levels."""
    power = abs(np.fft.rfft((audio - audio.mean()) * np.hanning(len(audio)))) ** 2
    peak = int(power.argmax())
    if peak < 6 or peak * rate > 300 * len(audio):
        return False
    # The Hann taper spreads a tone across several bins. Allow for
    # twice the bin rounding error at the second harmonic.
    fundamental = power[peak - 2 : peak + 3].sum()
    harmonic = power[2 * peak - 3 : 2 * peak + 4].sum()
    # An alternating FSK word also has odd harmonics. Require an even
    # component before allowing a third harmonic to explain the rest.
    if peak >= 9 and harmonic > 0.01 * power.sum():
        harmonic += power[3 * peak - 4 : 3 * peak + 5].sum()
    return harmonic > 0.02 * power.sum() and fundamental + harmonic > 0.97 * power.sum()


def _fractional_stop_clock(channel, rate, baud):
    """Check whether fractional stop bits shifted the apparent FSK clock."""
    period = rate / baud
    if len(channel) < 65 * period:
        return None
    audio = np.angle(channel[1:] * channel[:-1].conj())
    smooth = uniform_filter1d(audio, max(1, round(0.2 * period)))
    smooth -= np.mean(np.percentile(smooth, [10, 90]))
    # Interpolate crossings so quantized sample positions do not create
    # an apparent timing bias at low samples per symbol.
    indices = np.flatnonzero(np.diff(smooth > 0))
    edges = indices - smooth[indices] / (smooth[indices + 1] - smooth[indices])
    runs = np.diff(edges) / period
    singles = runs[(runs > 0.75) & (runs < 1.2)]
    if len(singles) < 12:
        return None
    ratio = np.median(singles)
    # An uninterrupted 7.5-symbol character can produce a strong line
    # at 7/7.5 of the clock. Require a better fit to whole symbols AND
    # a distinct population of half-symbol remainders on the new grid.
    if not 0.92 < ratio < 0.975:
        return None
    scaled = runs / ratio
    residual = abs(scaled - np.rint(scaled))
    original = np.mean(abs(runs - np.rint(runs)) < 0.1)
    if np.mean(residual < 0.1) > max(0.65, original + 0.12) and np.mean(residual > 0.35) > 0.1:
        return float(baud / ratio)
    return None


def _fsk_word_timing(audio, rate, clock, separation):
    """Check a slow clock against the time spent on each frequency."""
    # A highly asymmetric idle word can put its repetition rate above
    # the actual clock in the edge spectrum. Quartiles can also land
    # halfway through the transition into a short minority state.
    period = rate / clock
    smooth = uniform_filter1d(audio, max(1, round(0.08 * period)))
    low, high = np.percentile(smooth, [10, 90])
    edges = np.flatnonzero(np.diff(smooth > (low + high) / 2))
    lengths = np.diff(edges)
    if len(lengths) < 12:
        return clock, separation
    # Repeated three- and four-symbol runs can look like alternating
    # 0.86 and 1.14 symbol intervals at a false clock. Neither looks
    # particularly short, but both consistently miss the proposed grid.
    units = lengths / period
    residual = abs(units - np.rint(units))
    short = np.mean(units < 0.65) >= 0.1
    if not short and np.mean(residual > 0.12) < 0.5:
        # Unequal mark and space occupancy can bias a quartile into
        # a transition. Give each complete run one sample at its centre.
        if np.mean(residual < 0.1) > 0.9 and len(lengths) >= 16:
            levels = smooth[(edges[:-1] + edges[1:]) // 2]
            left, right = levels[::2], levels[1::2]
            settled = abs(np.median(left) - np.median(right))
            if max(left.std(), right.std()) < 0.08 * settled and settled > 1.12 * separation:
                separation = float(settled)
        return clock, separation

    # Require an observable one-symbol run and repeated agreement with
    # one grid. Long plateaus can still establish the separation when
    # the clock is ambiguous, for example with fractional stop bits.
    fallback = None if short else separation
    unit = np.percentile(lengths, 8)
    counts = np.rint(lengths / unit)
    if unit < 4 or np.any(counts < 1):
        return None, fallback
    unit = lengths.sum() / counts.sum()
    if np.mean(abs(lengths / unit - counts) < 0.12) < 0.95:
        return None, fallback
    return float(rate / unit), float(high - low)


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
                if (not clock or clock < 1000) and _harmonic_hum(frequencies, sample_rate):
                    return None
                if clock and bandwidth > 2 * clock:
                    clock, separation = _fsk_word_timing(
                        frequencies, sample_rate, clock, separation
                    )
                    if separation is None:
                        return _Hint(ModulationType.FSK)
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


def _am_envelope(channel, spectrum, sample_rate, bandwidth):
    """Check that modulation is mainly in phase with the carrier."""
    segments, bins = spectrum.shape
    length = len(channel) // segments
    rows = channel[: segments * length].reshape(segments, length)
    # Remove each segment's carrier, then refine the FFT estimate from
    # the phase difference between halves to suppress residual rotation.
    t = np.arange(length)
    base = rows * np.exp(-2j * np.pi * spectrum.argmax(axis=1)[:, None] * t / bins)
    half = length // 2
    change = base[:, -half:].mean(axis=1) * base[:, :half].mean(axis=1).conj()
    base *= np.exp(-1j * np.angle(change)[:, None] * t / (length - half))
    aligned = base * base.mean(axis=1)[:, None].conj()
    # Slow fading also varies along the carrier axis. Require in-phase
    # modulation after subtracting a local baseline on both axes. For
    # narrow sidebands, average longer to preserve modulation down to 20 Hz.
    interval = 0.02 if bandwidth < 250 else 0.01
    # Two 20 Hz sidebands span at least 40 Hz. Below that, keep
    # the shorter interval so a slow fade cannot masquerade as audio.
    if 40 <= bandwidth < 100:
        interval = 0.04
    width = min(length, max(1, round(interval * sample_rate)))
    aligned -= uniform_filter1d(aligned, width, axis=1)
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


def _clock_harmonic(channel, rate, clock):
    """Test whether a measured PSK clock is a second or third harmonic."""
    # Envelope dips can repeat within a symbol. Phase changes across one
    # apparent symbol should instead concentrate at the true boundaries.
    lag = round(rate / clock)
    if lag < 2 or len(channel) < 48 * lag:
        return 1
    energy = np.abs(channel[lag:] - channel[:-lag]) ** 2
    angle = -2j * np.pi * clock * np.arange(len(energy)) / rate
    centered = energy - energy.mean()
    threshold = 2 * abs(centered @ np.exp(angle))
    for multiple, depth in ((2, 0.40), (3, 0.55)):
        if abs(centered @ np.exp(angle / multiple)) > max(depth * energy.sum(), threshold):
            return multiple
    return 1


def _phase_rows(channel, rate):
    """Keep carrier drift small within each coherent interval."""
    n = len(channel)
    segments = min(16, max(1, int(n / (0.06 * rate))))
    length = n // segments
    a = abs(channel)
    rows = (channel / np.maximum(a, 0.1 * a.mean()))[: length * segments].reshape(segments, length)
    return rows


def _idle_quadrature(channel, rate):
    # Shared idle symbols can make QPSK look binary. Squaring flips
    # the minority axis, while fourth powers align both axes.
    rows = _phase_rows(channel, rate)
    length = rows.shape[1]
    size = next_fast_len(4 * length)
    spectrum = abs(np.fft.fft(rows**2, size, axis=1))
    return (
        _opposite_phase(rows, spectrum, 2) > 0.02
        and np.median(abs(np.fft.fft(rows**4, size, axis=1)).max(axis=1)) > 0.48 * length
    )


def _opposite_phase(rows, spectrum, order, envelope=None):
    """Measure phase reversals after removing each block's carrier and phase."""
    length = rows.shape[1]
    phase = rows**order * np.exp(
        -2j * np.pi * spectrum.argmax(axis=1)[:, None] * np.arange(length) / spectrum.shape[1]
    )
    phase *= np.exp(-1j * np.angle(phase.sum(axis=1))[:, None])
    if envelope is not None:
        # Overmodulated AM and noise near envelope nulls also reverse
        # phase. Idle PSK spends entire symbols near full amplitude on
        # the opposite side of the carrier.
        magnitude = envelope[: rows.size].reshape(rows.shape)
        return np.mean((phase.real < -0.75) & (magnitude > 0.65 * np.median(magnitude)))
    return np.mean(phase.real < -0.75)


def _candidate(channel, sample_rate, bandwidth, span):
    """Conservative first-pass hints for an isolated signal, never decoder settings."""
    if not np.any(channel):
        return None

    # Squaring removes BPSK sign changes. QPSK needs the fourth power.
    # Look for a coherent line near the estimated carrier, allowing residual offset.
    # Interpolate between bins so a half-bin offset does not hide a coherent line.
    rows = _phase_rows(channel, sample_rate)
    length = rows.shape[1]
    fft_size = next_fast_len(4 * length)
    frequencies = np.fft.fftfreq(fft_size, 1 / sample_rate)
    envelope = np.abs(channel)
    spread = np.std(envelope) / np.mean(envelope)
    for order in (1, 2, 4):
        spectrum = np.abs(np.fft.fft(rows**order, fft_size, axis=1)) / length
        peaks = spectrum[:, np.abs(frequencies) <= order * bandwidth * 0.1].max(axis=1)
        line = np.median(peaks)
        if 0.13 < spread < 0.55 and order > 1 and line > 0.18:
            shaped = pulse_shaped_psk(channel, sample_rate, bandwidth, order)
            if shaped:
                mode, clock = shaped
                harmonic = 1 if mode == "oqpsk" else _clock_harmonic(channel, sample_rate, clock)
                return _Hint(mode, clock, harmonic=harmonic)
        if line < 0.58:
            continue
        if order == 1:
            # Long idle runs leave a carrier with occasional phase flips.
            # Require envelope variation too, since quiet FM speech can
            # briefly rotate away from a strong carrier.
            if (
                spread > 0.1
                and line > 0.8
                and 0.012 < _opposite_phase(rows, spectrum, 1, envelope) < 0.09
            ):
                coherent = np.abs(np.fft.fft(rows**4, fft_size, axis=1)).max(axis=1) / length
                if coherent.min() > 0.5:
                    return _DIGITAL
            # Reject deep keying and phase modulation with a residual carrier.
            if (
                line > 0.85
                and 0.15 < spread < 0.55
                and np.percentile(envelope, 5) > 0.1 * np.mean(envelope)
                and _am_envelope(channel, spectrum, sample_rate, bandwidth)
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
            if mode == ModulationType.QPSK:
                # Staggered transitions make shallower envelope dips. Accept
                # the weaker clock only with independent alternating-axis
                # evidence. Never use it to estimate ordinary QPSK baud.
                edge_clock = clock or _symbol_clock(edges, sample_rate, bandwidth, min_depth=0.08)
                if edge_clock and offset_qpsk(channel, sample_rate, edge_clock):
                    return _Hint("oqpsk", edge_clock / 2)
            harmonic = _clock_harmonic(channel, sample_rate, clock) if clock else 1
            return _Hint(mode, clock, harmonic=harmonic)
        return None
    if spread < 0.20:
        coherent = coherent_fsk(channel, sample_rate, bandwidth, span)
        if coherent is not None:
            mode, baud, deviation, width = coherent
            return _Hint(mode, baud, deviation, transition_width=width)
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
    wide = None
    for radius in (1.75 * extent, 1.4 * extent):
        spectrum[bins > radius] = 0
        filtered = np.fft.ifft(spectrum)
        hint = _candidate(filtered, rate, bandwidth, 2 * radius)
        if hint is _DIGITAL:
            return _DIGITAL
        if not hint or hint.mode != "nfm":
            return None
        if wide is None:
            # The tighter filter can truncate real excursions. Use it
            # to confirm the label, retaining the wider measurement.
            wide = hint
    return wide


def _nfm_deviation(iq, rate, center, extent, available):
    """Measure the full observation so syllables between votes count too."""
    # Keep room for voice sidebands while excluding adjacent channels.
    # The same channel must fit on both sides of the power centroid.
    radius = min(available, max(5000, 1.75 * extent))
    size = next_fast_len(len(iq))
    spacing = rate / size
    half = int(radius / spacing)
    carrier = round(center / spacing)
    # Translate and decimate in the frequency domain. Padding to a fast
    # length avoids costly prime-sized FFTs on arbitrary recording tails.
    length = min(size, next_fast_len(round(max(48000, 4 * radius) / spacing)))
    spectrum = np.fft.fft(iq, size)
    base = np.zeros(length, dtype=complex)
    bins = np.arange(-half, half + 1)
    base[bins] = spectrum[(carrier + bins) % size]
    channel = np.fft.ifft(base)[: len(iq) * length // size]
    audio_rate = spacing * length
    # A short phase difference suppresses noise without wrapping the
    # expected swing. Fractional-bin tuning error cancels in the range.
    lag = max(1, round(audio_rate / max(6500, 3.5 * extent)))
    phase = np.angle(channel[lag:] * channel[:-lag].conj())
    # Phase is unreliable in dropouts. A brief interfering carrier also
    # produces rapid beating even when the mean level looks plausible.
    # Use a local envelope test so a loud FM syllable still counts.
    amplitude = np.abs(channel)
    typical = np.median(amplitude)
    width = max(1, round(audio_rate * 0.001))
    level = uniform_filter1d(amplitude, width)
    ripple = uniform_filter1d((amplitude - level) ** 2, width)
    stable = (level > 0.45 * typical) & (level < 1.45 * typical) & (ripple < (0.23 * level) ** 2)
    valid = stable[lag:] & stable[:-lag]
    if valid.mean() < 0.5:
        return None
    if extent < 3300:
        # A narrow voice signal has little energy above the speech band.
        # Discriminator noise rises with frequency and biases both tails.
        taps = firwin(2 * round(0.0006 * audio_rate) + 1, 3300, fs=audio_rate)
        phase = np.convolve(phase, taps, mode="same")
    low, high = np.percentile(phase[valid], [0.5, 99.5])
    swing = float((high - low) * audio_rate / (4 * np.pi * lag))
    if extent < 1500 and valid.all():
        # On a sustained low tone, noise sets the percentile tails.
        # Estimate peak swing from the tone's integrated power only
        # when it accounts for nearly all the discriminator energy.
        taper = np.hanning(len(phase))
        power = abs(np.fft.rfft((phase - phase.mean()) * taper)) ** 2
        peak = int(power.argmax())
        if 6 <= peak <= 300 * len(phase) / audio_rate:
            line = power[peak - 2 : peak + 3].sum()
            if line > 0.9 * power.sum():
                amplitude = 2 * np.sqrt(line / (len(phase) * np.dot(taper, taper)))
                swing = float(amplitude * audio_rate / (2 * np.pi * lag))
    return swing if 500 <= swing <= 7500 else None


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
            # Allow slow propagation fades only when the carrier remains
            # present and the envelope is locally steady throughout.
            baseline = uniform_filter1d(envelope, max(1, round(rate * 0.01)))
            if baseline.min() <= 0.2 * envelope.mean() or (envelope / baseline).std() >= 0.12:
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
            # The narrower passband permits cheaper competing-mode checks.
            # Keep at least three samples per passband cycle and enough
            # sample rate for the audio and transition tests.
            stride = max(1, int(rate / max(48000, 6 * radius)))
            other = _candidate(filtered[::stride], rate / stride, bandwidth, 2 * radius)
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
    steady = True
    if snr >= 12 and bandwidth <= max(600, 4 * resolution):
        tone = float(positions[np.argmax(density)]) + vfo_offset_hz
        keying, steady = carrier_evidence(iq, sample_rate, tone)
        if keying:
            return SignalAnalysis(
                "detected", len(iq), resolution, peak, offset, bandwidth, snr, keying
            )

    if snr < 7 or width <= 4:
        # Compare to the original PSD resolution, before any decimation.
        # A narrow carrier alone does not establish CW keying.
        candidate = "carrier" if snr >= 12 and steady else None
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

    def windows(length):
        mixer = np.exp(-2j * np.pi * (vfo_offset_hz + offset) * np.arange(length) / sample_rate)
        outside = np.abs(np.fft.fftfreq(length, 1 / sample_rate) + offset) > span_hz / 2

        def isolate(start):
            spectrum = np.fft.fft(iq[start : start + length] * mixer)
            spectrum[outside] = 0
            return np.fft.ifft(spectrum)[::factor]

        return (0, (len(iq) - length) // 2, len(iq) - length), isolate

    length = size * factor
    starts, isolate = windows(length)
    initial: dict[int, tuple[np.ndarray, _Hint]] = {}
    limit = min(32768, 4 * size)
    if (
        factor == 1
        and 3500 <= bandwidth <= 14000
        and snr >= 12
        and size < 0.16 * sample_rate <= limit
    ):
        # Drift can smear PSK carrier lines across a long voice window.
        # Keep a consistent non-voice decision at the original resolution.
        for start in starts:
            channel = isolate(start)
            short = _candidate(channel, sample_rate, bandwidth, span_hz)
            if short is None or short is _DIGITAL or short.mode == "nfm":
                initial.clear()
                size = length = limit
                starts, isolate = windows(length)
                break
            initial[start] = (channel, short)
    extent = max(offset - positions[low], positions[high] - offset) + resolution / 2
    # A short burst or a changing channel should not get a mode from a single window.
    hints: list[_Hint] = []
    quiet_carriers = 0
    ambiguous_tones: list[int] = []
    clocks: list[float] = []
    psk_channels: list[np.ndarray] = []
    frame_clocks = []
    fsk_ripple = []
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
    check_bursts = 3500 <= bandwidth <= 16000 and snr >= 12 and length >= 0.08 * sample_rate

    ambiguous_fm = False
    steady_windows = 0
    for start in starts:
        if start in initial:
            channel, hint = initial[start]
        else:
            channel = isolate(start)
            hint = _candidate(channel, sample_rate / factor, bandwidth, span_hz)
        if hint is None and snr >= 12 and not sideband:
            hint = _adaptive_nfm(channel, sample_rate / factor, bandwidth, extent, available)
        if check_bursts and (hint is None or hint.mode == "nfm"):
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
            timing = _transition_clock(
                channel, sample_rate / factor, bandwidth, clocks, ambiguous_tones
            )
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
        # A data block on one side of a join can be hidden by speech on
        # the other. Withhold NFM without claiming a measured symbol clock.
        if (
            length >= 0.075 * sample_rate
            and 1200 <= bandwidth <= 16000
            and (hint is None or hint.mode == "nfm")
            and _steady_keying(channel, sample_rate / factor)
        ):
            steady_windows += 1
            # Require repeated evidence in longer observations so a
            # single clipped syllable cannot rule out voice.
            ambiguous_fm = len(iq) < 0.8 * sample_rate or steady_windows >= 2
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
                ambiguous_fm=ambiguous_fm,
            )
        if hint.mode in ("bpsk", "qpsk"):
            psk_channels.append(channel)
        if hint.mode in fsk_modes and hint.baud:
            frame_clocks.append(_fractional_stop_clock(channel, sample_rate / factor, hint.baud))
            # A narrow receiver filter rounds abrupt FSK transitions
            # but also changes their amplitude at the symbol clock.
            # Measure before further filtering in the transition fit.
            power = np.abs(channel) ** 2
            phase = -2j * np.pi * hint.baud * np.arange(len(channel)) / (sample_rate / factor)
            fsk_ripple.append(abs((power - power.mean()) @ np.exp(phase)) / power.sum())
        hints.append(hint)

    if ambiguous_fm or (
        len(ambiguous_tones) == 3 and len(set(ambiguous_tones)) == 1 and bandwidth <= 25000
    ):
        return SignalAnalysis(
            "detected", len(iq), resolution, peak, offset, bandwidth, snr, ambiguous_fm=True
        )

    # Short raw snapshots can make shaped FSK resemble voice. Keep any
    # timing veto above. Only a consistent stereo pilot supports an
    # analog FM decision on less than 240 ms of observation.
    if len(iq) < 0.24 * sample_rate and hints:
        if hints[0].mode == "nfm":
            return SignalAnalysis("detected", len(iq), resolution, peak, offset, bandwidth, snr)
        if hints[0].mode == "wfm" and not all(h.pilot for h in hints):
            # Individual windows may be too short to resolve the pilot.
            # Use a longer, channel-filtered observation to confirm it.
            _, full = windows(len(iq))
            if not _stereo_pilot(full(0), sample_rate / factor):
                return SignalAnalysis("detected", len(iq), resolution, peak, offset, bandwidth, snr)

    # Decimation can leave gaps between the three voting windows. Bridge
    # them with overlapping timing checks so bursts cannot hide there.
    # These extra windows can veto voice but never add votes for it.
    if check_bursts and (hints or check_voice) and all(h.mode == "nfm" for h in hints):
        overlap = min(length // 2, round(0.10 * sample_rate))
        stride = length - overlap
        for left, right in zip(starts, starts[1:]):
            intervals = (right - left + stride - 1) // stride
            for index in range(1, intervals):
                start = left + index * (right - left) // intervals
                section = isolate(start)
                # A burst can straddle the voting windows without leaving
                # a measurable clock. Preserve a definite timing veto first.
                if _clocked_burst(section, sample_rate / factor):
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

                # Overlapping windows can sample the same clipped syllable
                # repeatedly. Long captures have more chances for this,
                # so require stronger evidence of uncorrelated modulation.
                short = len(iq) < 0.8 * sample_rate
                if _steady_keying(
                    section, sample_rate / factor, pitch_limit=0.30 if short else 0.18
                ):
                    return SignalAnalysis(
                        "detected",
                        len(iq),
                        resolution,
                        peak,
                        offset,
                        bandwidth,
                        snr,
                        ambiguous_fm=True,
                    )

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
    mode = hints[0].mode
    baud = _consistent([h.baud for h in hints], 0.04)
    if baud and len(frame_clocks) == 3:
        baud = _consistent(frame_clocks, 0.02) or baud
    if mode in ("bpsk", "qpsk"):
        mode, baud = _psk_settings(hints, psk_channels, sample_rate / factor, bandwidth)
        if mode is None:
            return SignalAnalysis(
                "detected", len(iq), resolution, peak, offset, bandwidth, snr, digital_timing=True
            )
    deviation = _consistent([h.deviation for h in hints], 0.25)
    if mode == "nfm" and snr >= 15:
        deviation = _nfm_deviation(iq, sample_rate, vfo_offset_hz + offset, extent, available)
    if mode in fsk_modes and (len({h.mode for h in hints}) > 1 or not baud or not deviation):
        mode = ModulationType.FSK
        # Noise can move one Gaussian fit just below the threshold.
        # Require consistent widths in symbol periods across all windows
        # and enough bandwidth to resolve genuinely abrupt edges.
        if (
            baud
            and deviation
            and span_hz >= 4 * baud
            and sum(h.mode == ModulationType.GFSK for h in hints) >= 2
            and all(h.mode != ModulationType.GMSK and h.transition_width >= 0.15 for h in hints)
            and max(h.transition_width for h in hints) - min(h.transition_width for h in hints)
            <= 0.05
        ):
            mode = ModulationType.GFSK
    if (
        mode in (ModulationType.GFSK, ModulationType.GMSK)
        and fsk_ripple
        and np.mean(fsk_ripple) > 0.015
    ):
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

    def compatible(result, initial_offset):
        return not (
            result.status != "detected"
            or result.digital_timing
            or result.ambiguous_fm
            or result.sideband_hint
            or result.candidate not in (None, "carrier", "nfm")
            or result.snr_db is None
            or result.snr_db < 12
            or result.bandwidth_hz is None
            or result.bandwidth_hz > 25000
            or result.offset_hz is None
            or initial_offset is None
            or abs(result.offset_hz - initial_offset) > 500
        )

    first = None
    prefix = None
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
        if not compatible(result, first.offset_hz):
            return first
        # Extend only a genuinely inconclusive first block. Preserve its
        # samples before a streaming caller can reuse the input buffer.
        if index == 0 and first.candidate is None and first.samples <= MAX_SAMPLES // 2:
            prefix = samples.copy()
        elif index == 1 and prefix is not None and len(samples) == len(prefix):
            # Both halves have independently passed the continuity and
            # timing checks above. Recheck the join for bursts as well.
            pair = np.concatenate((prefix, samples))
            combined = analyze_signal(
                pair,
                sample_rate,
                vfo_offset_hz,
                span_hz,
                vfo_is_carrier=vfo_is_carrier,
            )
            if not compatible(combined, first.offset_hz):
                return first
            if combined.candidate == "nfm":
                return replace(combined, supporting_snapshots=2)
            # A burst crossing the boundary can be diluted by speech in
            # both blocks. Check the middle before later speech can vote.
            start = len(prefix) // 2
            boundary = pair[start : start + len(prefix)]
            middle = analyze_signal(
                boundary,
                sample_rate,
                vfo_offset_hz,
                span_hz,
                vfo_is_carrier=vfo_is_carrier,
            )
            # A DCS code heard alone in a pause is itself narrow FSK with
            # the same width as the first block. It is not a data burst.
            pause = (
                middle.candidate == "fsk"
                and middle.bandwidth_hz is not None
                and first.bandwidth_hz is not None
                and middle.bandwidth_hz < 2500
                and middle.bandwidth_hz <= 1.1 * first.bandwidth_hz
                and _subaudible(boundary, sample_rate, vfo_offset_hz)
            )
            if (
                middle.digital_timing
                or middle.ambiguous_fm
                or (not pause and middle.candidate not in (None, "carrier", "nfm"))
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


def _subaudible(iq, sample_rate, offset):
    """Check for subaudible modulation in a possible squelch-only pause."""
    # Mix to the VFO, average before decimation, then suppress high
    # frequency discriminator noise before comparing audio bands.
    step = max(1, int(sample_rate / 16000))
    n = len(iq) // step * step
    base = iq[:n] * np.exp(-2j * np.pi * offset * np.arange(n) / sample_rate)
    base = base.reshape(-1, step).mean(axis=1)
    base = np.convolve(base, np.ones(4) / 4, "valid")
    audio = np.angle(base[1:] * base[:-1].conj())
    power = np.abs(np.fft.rfft((audio - audio.mean()) * np.hanning(len(audio)))) ** 2
    freqs = np.fft.rfftfreq(len(audio), step / sample_rate)
    return power[freqs < 300].sum() > 0.85 * power[freqs < 3000].sum()


def _psk_settings(hints, channels, rate, bandwidth):
    mode = hints[0].mode
    rates = [hint.baud for hint in hints]
    baud = _consistent(rates, 0.04)
    if baud and all(h.harmonic == hints[0].harmonic for h in hints):
        baud /= hints[0].harmonic
    elif not baud and all(rates):
        baud = _psk_fundamental(rates, channels, rate)

    if baud and baud > 0.5 * bandwidth:
        # A spur can beat with PSK and produce a strong envelope line.
        # Check for an independent, much slower transition clock.
        other_mode, other = _transition_baud(channels, rate, bandwidth, mode)
        if other and other_mode == mode and other < 0.45 * baud:
            baud = other
    elif not baud and not all(rates):
        mode, baud = _transition_baud(channels, rate, bandwidth, mode)
    if mode == "bpsk" and (baud is None or any(h.harmonic != 1 for h in hints)):
        if all(_idle_quadrature(c, rate) for c in channels):
            mode = ModulationType.QPSK
    if not baud or mode == "oqpsk":
        return mode, baud
    initial_baud = baud
    mode, baud = _psk_transitions(channels, rate, mode, baud, bandwidth)
    # Wide rectangular signals can show large changes in scatter just
    # from receiver tilt. Only check the eye on narrower pulse shapes.
    if (
        baud
        and baud == initial_baud
        and bandwidth > 1.55 * baud
        and all(_possible_word_clock(c, rate, baud, bandwidth) for c in channels)
    ):
        return mode, None
    if not baud:
        return mode, None
    if bandwidth > 3 * baud:
        if bandwidth > 4 * baud and _paired_clock(channels, rate, baud, wide=True):
            return mode, None
        return mode, baud
    eyes = [_psk_eye(z, rate, baud) for z in channels]
    # A repeating idle word can create both a false binary axis and
    # a stable spectral line unrelated to the actual clock.
    if sum(repetitive for _, repetitive in eyes) >= 2:
        return (None, None) if mode == "bpsk" else (mode, None)
    if bandwidth > 1.65 * baud and _paired_clock(channels, rate, baud):
        return mode, None
    if np.mean([scatter for scatter, _ in eyes]) > 0.045:
        # Fading and brief gaps disturb the eye too. Require the same
        # competing clock to displace the main one in at least two windows.
        clocks: list[float] = []
        for channel in channels:
            other = _competing_clock(channel, rate, baud)
            if other is None:
                continue
            if any(abs(other - previous) < 0.01 * other for previous in clocks):
                return mode, None
            clocks.append(other)
    return mode, baud


def _paired_clock(channels, rate, baud, *, wide=False):
    """Check for a faster shaped clock hidden by paired idle symbols."""
    evidence = []
    for channel in channels:
        # Pairing creates a strong envelope line at half the symbol
        # rate. Short unpaired bursts can leave a much weaker full line.
        power = abs(channel) ** 2
        total = power.sum()
        if not total:
            return False
        phase = np.exp(-2j * np.pi * np.arange(len(channel)) * baud / rate)
        centered = power - power.mean()
        slow = abs(centered @ phase) / total
        fast = abs(centered @ (phase * phase)) / total
        # Rectangular pulses also have harmonics, but typically have a
        # spectral null at one baud and sidelobes farther out. A wider
        # shaped main lobe fills that null and then rolls off.
        freq = abs(np.fft.fftfreq(len(channel), 1 / rate)) / baud
        spectrum = abs(np.fft.fft(channel)) ** 2
        edge = spectrum[(freq >= 0.8) & (freq < 1.1)].sum()
        outer = spectrum[(freq >= 1.35) & (freq < 1.65)].sum()
        total_power = len(channel) * total
        evidence.append((slow, fast, edge / total_power, outer / total_power))
    slow, fast, edge, outer = np.median(evidence, axis=0)
    if wide:
        # A quarter-rate idle pattern can put the strongest line at
        # twice the estimate. Require energy beyond the first sidelobe.
        return fast > max(0.08, 2 * slow) and outer > 0.06
    return slow > 0.08 and fast > 0.007 and edge > max(0.018, 3 * outer)


def _possible_word_clock(channel, rate, baud, width):
    n = len(channel)
    # A repeated PSK word can produce a stronger line at a fraction
    # of the clock. Look for a competing line in the occupied main lobe.
    spectrum = abs(np.fft.fft(channel)) ** 2
    if np.partition(spectrum, -16)[-16:].sum() < 0.22 * spectrum.sum():
        return False
    size = next_fast_len(n * 2)
    energy = abs(channel) ** 2
    power = abs(np.fft.rfft(energy - energy.mean(), size))
    freq = np.fft.rfftfreq(size, 1 / rate)
    mask = (freq >= 0.74 * width) & (freq <= 1.1 * width)
    peak = np.argmax(power * mask)
    if power[peak] < 0.05 * energy.sum():
        return False
    # Rectangular pulses also have harmonics in their filtered
    # envelope. Require substantial energy inside the disputed band.
    f = abs(np.fft.fftfreq(n, 1 / rate))
    edge = (f > 0.76 * baud) & (f < 0.63 * freq[peak])
    return spectrum[edge].sum() > 0.025 * spectrum.sum()


def _competing_clock(channel, rate, baud):
    # Look for a second transition clock that dominates only part
    # of the snapshot. A persistent harmonic can be idle data.
    n = len(channel)
    if n * baud < 160 * rate:
        return None
    energy = abs(channel) ** 2
    size = next_fast_len(2 * n)
    spectrum = abs(np.fft.rfft(energy - energy.mean(), size))
    freq = np.fft.rfftfreq(size, 1 / rate) / baud
    mask = (freq > 0.26) & (freq < 1.9) & (abs(freq - 1) > 0.08)
    peak = int(np.argmax(spectrum * mask))
    if spectrum[peak] < 0.04 * energy.sum():
        return None
    # Compare local power at the two clocks in 40-symbol blocks.
    # A genuine switch should reverse which clock is stronger.
    chunk = round(40 * rate / baud)
    blocks = energy[: len(energy) // chunk * chunk].reshape(-1, chunk)
    signal = blocks - blocks.mean(axis=1, keepdims=True)
    phase = 2j * np.pi * np.arange(chunk) * baud / rate
    lines = abs(signal @ np.exp(np.outer(phase, [1, freq[peak]]))) / np.maximum(
        blocks.sum(axis=1)[:, None], 1e-12
    )
    strength = lines[:, 0] - lines[:, 1]
    if np.any(strength > 0.055) and np.any(strength < -0.055):
        return baud * freq[peak]
    return None


def _psk_eye(channel, rate, baud):
    """Check local eye quality at the proposed rate across independent data blocks."""
    power = abs(channel) ** 2
    period = rate / baud
    n = len(channel)
    line = (power - power.mean()) @ np.exp(-2j * np.pi * np.arange(n) / period)
    if abs(line) < 0.015 * power.sum() or n < 96 * period:
        return 0.0, False
    center = (-np.angle(line) / (2 * np.pi) % 1) * period
    y = channel[np.rint(np.arange(center, n - 1, period)).astype(int)]
    blocks = abs(y[: len(y) // 48 * 48]).reshape(-1, 48)
    scatter = blocks.std(axis=1) / np.maximum(blocks.mean(axis=1), 1e-12)
    if scatter.std() <= 0.045 and scatter.mean() <= 0.21:
        return scatter.std(), False
    # Exclude a strong off-center interferer before attributing a
    # concentration of spectral lines to a periodic idle word.
    spectrum = abs(np.fft.fft(channel)) ** 2
    peak = spectrum.argmax()
    if spectrum[peak] > 0.015 * spectrum.sum() and min(peak, n - peak) / n > 0.9 / period:
        return 0.0, False
    # Short observations concentrate even random symbols in a few bins.
    # Approximate the fraction in the top 16 for exponentially distributed
    # power, using one independent frequency bin per observed symbol.
    bins = 16 * period / n
    threshold = max(0.22, 1.35 * bins * (1 - np.log(bins)))
    repetitive = np.partition(spectrum, -16)[-16:].sum() > threshold * spectrum.sum()
    # At low SNR every block can be diffuse. A changing clock needs
    # at least one relatively clean block for comparison.
    return (scatter.std() if scatter.min() < 0.24 else 0.0), repetitive


def _transition_baud(channels, rate, bandwidth, mode):
    """Require a clock in the complex steps when envelope dips are weak."""
    lag = max(1, round(0.5 * rate / bandwidth))
    clocks = []
    cleaned = []
    for channel in channels:
        # Remove a single off-center interferer before measuring steps.
        spectrum = np.fft.fft(channel)
        power = np.abs(spectrum) ** 2
        peak = power.argmax()
        if (
            power[peak] > 0.04 * power.sum()
            and min(peak, len(channel) - peak) * rate / len(channel) > 0.2 * bandwidth
        ):
            spectrum[np.arange(peak - 3, peak + 4) % len(channel)] = 0
            channel = np.fft.ifft(spectrum)
        cleaned.append(channel)
        edges = np.abs(channel[lag:] - channel[:-lag]) ** 2
        clock = _symbol_clock(edges, rate, bandwidth, min_depth=0.13)
        if not clock:
            return mode, None
        clocks.append(clock)
    channels = cleaned
    baud = _consistent(clocks, 0.04)
    if baud is None or baud < 0.12 * bandwidth:
        return mode, None
    if mode == ModulationType.QPSK:
        # A staggered waveform produces two slots per symbol. A weak
        # alternating-axis result must not set a doubled QPSK rate.
        staggered = [offset_qpsk(c, rate, baud) for c in channels]
        if all(staggered):
            return "oqpsk", baud / 2
        if any(staggered):
            return None, None
    # Don't assign a rate from one active portion, or when the
    # transmitter switches between paired and independent symbols.
    for channel in channels:
        changes, _ = _psk_steps(channel, rate, baud)
        if changes is None:
            return mode, None
        if mode == ModulationType.QPSK and np.mean(changes > 2.45) < 0.04:
            return mode, None
        active = np.lib.stride_tricks.sliding_window_view(changes > np.pi / 3, 64)[::32]
        if any(np.any(active[:, i::2].sum(axis=1) < 3) for i in (0, 1)):
            return mode, None
    return mode, baud


def _psk_steps(channel, rate, baud, *, binary=False, shaped=False):
    """Estimate phase changes at the centers of clocked symbols."""
    spacing = rate / baud
    lag = round(spacing / 3)
    if lag < 2 or len(channel) < 96 * spacing:
        return None, False
    # The transition line's phase locates the symbol boundaries. Include
    # the half-lag delay of the difference before sampling the centers.
    energy = np.abs(channel[lag:] - channel[:-lag]) ** 2
    line = (energy - energy.mean()) @ np.exp(-2j * np.pi * np.arange(len(energy)) / spacing)
    diffuse = abs(line) <= 0.45 * energy.sum()
    if not diffuse:
        boundary = lag / 2 - np.angle(line) * spacing / (2 * np.pi)
        center = boundary + spacing / 2
    else:
        if not shaped:
            return None, False
        # Nyquist-shaped pulses overlap at transitions. Their power
        # peaks near the symbol centers, where the eye should be open.
        power = np.abs(channel) ** 2
        line = (power - power.mean()) @ np.exp(-2j * np.pi * np.arange(len(power)) / spacing)
        if abs(line) < 0.025 * power.sum():
            return None, False
        center = (-np.angle(line) / (2 * np.pi) % 1) * spacing
    centers = np.arange(center, len(channel) - 1, spacing)
    symbols = channel[np.rint(centers).astype(int)]
    # A transmitter alternating rates can give a plausible global
    # eye, but the amplitude scatter changes between short blocks.
    unstable = False
    if diffuse:
        blocks = np.abs(symbols[: len(symbols) // 48 * 48]).reshape(-1, 48)
        scatter = blocks.std(axis=1) / np.maximum(blocks.mean(axis=1), 1e-12)
        unstable = scatter.std() > 0.045 and scatter.max() > 0.25
        if np.std(abs(symbols)) > 0.22 * np.mean(abs(symbols)):
            return None, scatter.std() > 0.065 and scatter.min() < 0.19 and scatter.max() > 0.30
    change = symbols[1:] * symbols[:-1].conj()
    valid = np.abs(change) > 0.45 * np.median(np.abs(channel)) ** 2
    if valid.mean() < 0.9:
        return None, False
    if binary:
        # A passband slope can shift the spectral centroid and rotate
        # every apparent BPSK step by a quarter turn. Squaring cancels
        # sign changes before estimating that common rotation.
        unit = change[valid] / np.abs(change[valid])
        change *= np.exp(-0.5j * np.angle(np.mean(unit**2)))
    # Keep parity for the idle-pattern check even across a weak symbol.
    return np.where(valid, np.abs(np.angle(change)), np.nan), unstable


def _rotating_phase(channel, rate, baud):
    """Look for alternating constellations in differential pi/4 signals."""
    # Fourth powers cancel ordinary QPSK. Odd eighth turns instead
    # reverse sign every symbol, creating two lines spaced one baud
    # apart. Their separation survives a common tuning error.
    n = len(channel)
    size = next_fast_len(2 * n)
    envelope = np.abs(channel)
    phase = channel / np.maximum(envelope, 0.1 * envelope.mean())
    lines = np.abs(np.fft.fft(phase**4, size))
    peak = lines.argmax()
    shift = round(baud * size / rate)
    adjacent = (peak + np.array([-shift, shift])[:, None] + np.arange(-2, 3)) % size
    # Pulse-shaped QPSK can have two similar sidebands. A rotating
    # constellation has a dominant pair and a much weaker third line.
    weaker, stronger = np.sort(lines[adjacent].max(axis=1))
    if stronger <= max(0.10 * n, 0.55 * lines[peak]):
        return False
    if stronger > 1.7 * weaker:
        return True
    # An uneven passband can strengthen the third line. In that case
    # compare the peak with the center of the occupied band. Restrict
    # the measurement to the main lobe to exclude neighboring signals.
    freq = np.fft.fftshift(np.fft.fftfreq(n, 1 / rate))
    power = np.abs(np.fft.fftshift(np.fft.fft(channel))) ** 2
    power[np.abs(freq) > 0.9 * baud] = 0
    bounds = np.searchsorted(np.cumsum(power), power.sum() * np.array([0.005, 0.995]))
    center = freq[bounds].mean()
    distance = abs(np.fft.fftfreq(size, 1 / rate)[peak] - 4 * center)
    return 0.3 * baud < distance < 0.7 * baud


def _psk_transitions(channels, rate, mode, baud, bandwidth):
    # Paired idle symbols can simulate half the true clock. Real data
    # must change phase on both even and odd edges of the faster grid.
    moving = 0
    doubled = True
    # Two different clocks can populate both parities without either
    # ever changing on consecutive edges of the proposed faster grid.
    adjacent = False
    runs = 0
    for channel in channels:
        steps, unstable = _psk_steps(channel, rate, 2 * baud, shaped=bandwidth < 3 * baud)
        moving += int(unstable)
        if steps is not None:
            active = steps > np.pi / 3
            adjacent |= np.mean(active[:-1] & active[1:]) >= 0.01
            # Two clocks in a 3:2 ratio can mimic pairs or triples of
            # changes on the doubled grid. Independent quadrature data
            # also produces longer runs in multiple voting windows.
            runs += int(np.any(active[:-3] & active[1:-2] & active[2:-1] & active[3:]))
        if steps is None or any(np.mean(steps[i::2] > np.pi / 3) < 0.025 for i in (0, 1)):
            doubled = False
            if not unstable:
                break
    if moving >= 2 or (doubled and not adjacent):
        return mode, None
    if doubled:
        if runs < 2:
            return mode, None
        baud *= 2
    elif mode == ModulationType.QPSK:
        # The initial clock itself can be a shared harmonic of two
        # rectangular signals. Both leave empty edges between changes.
        for channel in channels:
            steps, _ = _psk_steps(channel, rate, baud)
            if steps is None or np.any((steps[:-1] > np.pi / 3) & (steps[1:] > np.pi / 3)):
                break
        else:
            return mode, None

    if all(_rotating_phase(channel, rate, baud) for channel in channels):
        return None, None
    # A shared idle pattern on I and Q can look binary. Look for actual
    # quarter turns during data.
    if mode != ModulationType.BPSK:
        return mode, baud
    scores = []
    for channel in channels:
        steps, _ = _psk_steps(channel, rate, baud, binary=True, shaped=bandwidth < 1.5 * baud)
        if steps is None:
            return mode, baud
        scores.append((np.nanmean(np.cos(4 * steps)), np.mean(abs(steps - np.pi / 2) < 0.45)))
    if all(score > 0.5 and turns > 0.045 for score, turns in scores):
        mode = ModulationType.QPSK
    return mode, baud


def _psk_fundamental(rates, channels, sample_rate):
    """Resolve competing harmonics only when every window supports the same clock."""
    lowest = min(rates)
    for channel, measured in zip(channels, rates):
        multiple = round(measured / lowest)
        if multiple not in (1, 2, 3) or abs(measured / lowest - multiple) > 0.01:
            return None
        if multiple == 1:
            continue
        # A real symbol rate change can also look like an integer ratio.
        # Check for a coherent envelope dip at the lower rate in the very
        # window that selected the harmonic before reporting a setting.
        envelope = np.abs(channel)
        edges = np.maximum(np.median(envelope) - envelope, 0)
        phase = np.exp(-2j * np.pi * lowest * np.arange(len(edges)) / sample_rate)
        tapered = (edges - edges.mean()) * np.hanning(len(edges))
        strength = abs(tapered @ phase)
        if strength <= max(0.05 * edges.sum(), 0.4 * abs(tapered @ (phase**multiple))):
            return None
    return lowest


def _consistent(values, tolerance):
    if None in values:
        return None
    middle = float(np.median(values))
    if max(values) - min(values) > tolerance * middle:
        return None
    return middle
