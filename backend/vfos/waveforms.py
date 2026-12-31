"""Evidence for modulation subtypes within an isolated complex channel."""

from functools import lru_cache

import numpy as np
from scipy.special import erf


@lru_cache(maxsize=8)
def _bell_basis(rate):
    """Reuse the same tone projections across overlapping packet checks."""
    n = int(rate / 1200)
    t = np.arange(n) / rate
    basis = []
    for hz in (1200, 2200):
        wave = np.exp(2j * np.pi * hz * t)
        basis.append(np.linalg.qr(np.stack([wave.real, wave.imag], axis=1))[0])
    return tuple(basis)


def bell202(audio, rate) -> bool | None:
    """Return None for clocked tone pairs that better match another AFSK variant."""
    # Over one symbol the two tones are not orthogonal. Fit both sine
    # and cosine at each frequency, allowing any starting phase.
    period = rate / 1200
    n = int(period)
    count = int(len(audio) / period) - 2
    if n < 8 or count < 40:
        return False
    count = min(256, count)
    basis = _bell_basis(rate)
    samples = audio - np.mean(audio)
    scores = []
    sequences = []
    for phase in np.arange(8) / 8:
        starts = np.rint((np.arange(count) + phase) * period).astype(int)
        rows = samples[starts[:, None] + np.arange(n)]
        energy = np.sum(rows**2, axis=1)
        fits = np.array([np.sum((rows @ b) ** 2, axis=1) for b in basis])
        best = np.argmax(fits, axis=0)
        score = fits.max(axis=0) / np.maximum(energy, 1e-20)
        changes = np.count_nonzero(np.diff(best))
        if not 0.15 < best.mean() < 0.85 or changes < count * 0.15:
            return False
        scores.append(np.mean(score))
        sequences.append(best)
    # A 600-baud signal also fits a 1200-baud grid, but its changes
    # consistently use just one of the two possible boundary phases.
    optimum = int(np.argmax(scores))
    changes_at = np.flatnonzero(np.diff(sequences[optimum]))
    for divisor in (2, 3, 5):
        if np.bincount(changes_at % divisor).max() > 0.9 * len(changes_at):
            return False
    # Simultaneous tones and a continuous whistle have no timing contrast.
    if max(scores) <= 0.85 or max(scores) - min(scores) <= 0.055:
        return False
    # Fit both tones across repeated symbols. On a single symbol a
    # nearby tone can match almost as well as the Bell 202 frequency.
    sequence = sequences[optimum]
    t = np.arange(int(2 * period)) / rate
    for bit, frequencies in ((0, (1200, 1300)), (1, (2200, 1800, 2100, 2300, 2400))):
        pairs = np.flatnonzero((sequence[1:] == bit) & (sequence[:-1] == bit))
        if len(pairs) < 4:
            return False
        starts = np.rint((pairs + optimum / 8) * period).astype(int)
        rows = samples[starts[:, None] + np.arange(len(t))]
        pair_scores = []
        for hz in frequencies:
            wave = np.exp(2j * np.pi * hz * t)
            basis_pair = np.linalg.qr(np.stack([wave.real, wave.imag], axis=1))[0]
            pair_scores.append(np.sum((rows @ basis_pair) ** 2))
        if max(pair_scores[1:]) >= max(pair_scores[0], 0.8 * np.sum(rows**2)):
            return None
        if pair_scores[0] <= 0.8 * np.sum(rows**2):
            return False
    return True


def offset_qpsk(channel, rate, edge_clock):
    """Separate staggered quadrature transitions from simultaneous QPSK steps."""
    if not edge_clock or edge_clock > rate / 4:
        return False
    # Sample at the centres of the two half-symbol slots. For OQPSK,
    # squared transition vectors from alternate slots point opposite ways.
    step = rate / edge_clock
    phase = np.arange(len(channel)) * (2 * np.pi / step)
    dips = np.maximum(np.median(np.abs(channel)) - np.abs(channel), 0)
    start = np.angle(np.sum(dips * np.exp(1j * phase))) / (2 * np.pi) % 1
    points = np.arange((start + 0.5) * step, len(channel) - 1, step).round().astype(int)
    taps = channel[points]
    changes = np.angle(taps[1:] * taps[:-1].conj())
    active = np.abs(changes) > 0.8
    if active.sum() < 24 or np.mean(np.abs(changes[active]) > 2.45) > 0.03:
        return False
    # Require enough consecutive transitions to observe both axes.
    idx = np.flatnonzero(active)
    consecutive = np.diff(idx) == 1
    if consecutive.sum() < 10:
        return False
    # With independent data, a run of two consecutive quadrature updates
    # need not maintain its direction. Check the axis against slot parity.
    axes = np.diff(taps)[active] ** 2
    axes /= np.maximum(np.abs(axes), 1e-12)
    aligned = axes * (-1.0) ** idx
    return abs(np.mean(aligned[1:] * aligned[:-1].conj())) > 0.8


def shaped_fsk(channel, rate, clock, deviation):
    """Compare isolated frequency transitions with abrupt and Gaussian steps."""
    if not clock or rate / clock < 8:
        return None
    period = rate / clock
    lag = max(1, int(period * 0.08))
    if lag * deviation > rate * 0.35:
        return None
    inst = np.angle(channel[lag:] * channel[:-lag].conj()) * rate / (2 * np.pi * lag)
    inst -= np.median(np.percentile(inst, [25, 75]))
    inst /= deviation
    # Align opposite edges and retain only transitions with settled tones
    # on both sides. This avoids measuring the channel filter as pulse shaping.
    crossings = np.flatnonzero(np.diff(inst > 0))
    if len(crossings) < 16:
        return None
    radius = int(0.8 * period)
    valid = crossings[(crossings > radius) & (crossings + radius + 2 < len(inst))]
    if len(valid) < 16:
        return None
    valid = valid[:512]
    positions = valid + inst[valid] / (inst[valid] - inst[valid + 1])
    grid = np.linspace(-0.75, 0.75, 49)
    traces = np.interp(positions[:, None] + period * grid, np.arange(len(inst)), inst)
    traces *= np.sign(inst[valid + 1, None])
    settled = (traces[:, :5].mean(axis=1) < -0.75) & (traces[:, -5:].mean(axis=1) > 0.75)
    if settled.sum() < 16:
        return None
    profile = np.median(traces[settled], axis=0)
    # The integral of a Gaussian is an error function. Very fast edges
    # are indistinguishable from band-limited rectangular pulses.
    sigma = np.arange(0.04, 0.36, 0.01)
    models = erf(grid / (np.sqrt(2) * sigma[:, None]))
    errors = np.mean((models - profile) ** 2, axis=1)
    best = np.argmin(errors)
    if errors[best] > 0.009 or not 0.115 <= sigma[best] <= 0.29:
        return None
    index = 2 * deviation / clock
    if 0.43 <= index <= 0.54:
        # The quartile estimate can be biased by unbalanced repeated data.
        # Check the tones against half-index spacing before claiming GMSK.
        timing = _symbol_grid(inst * (index / 0.5), period)
        if timing and _repeated_tone_scale(*timing) is not None:
            return "gfsk"
        return "gmsk"
    return "gfsk"


def _symbol_grid(frequency, period):
    """Recover symbol centres and signs for a proposed clock."""
    # Smooth discriminator noise before estimating symbol timing. Keep
    # this window short compared with a Gaussian transition.
    length = max(1, round(period * 0.2))
    frequency = np.convolve(frequency, np.ones(length) / length, mode="valid")
    # Compare swing across candidate symbol phases.
    # Averaging over many symbols avoids triggering on individual noise crossings.
    count = min(512, int(len(frequency) / period) - 2)
    if count < 48:
        return None
    positions = period * (np.arange(count)[:, None] + np.arange(24) / 24)
    grid = np.arange(len(frequency))
    sampled = np.interp(positions, grid, frequency)
    strength = np.mean(abs(sampled), axis=0)
    if np.ptp(strength) < 0.09:
        return None
    # Centre on the valley between symbols, since long marks have flat tops.
    phase = (strength.argmin() + 12) % 24
    signs = np.sign(sampled[:, phase])
    return signs, positions[:, phase], frequency, period


def _transition_fit(frequency, period):
    """Recover a transition profile from a proposed clock, including slow edges."""
    timing = _symbol_grid(frequency, period)
    if timing is None:
        return None
    signs, centres, frequency, period = timing
    count = len(signs)
    grid = np.arange(len(frequency))
    changes = np.flatnonzero(np.diff(signs))
    if not 0.22 < len(changes) / count < 0.78:
        return None
    # A harmonic clock can duplicate every symbol. Both parities must change.
    if not 0.15 < np.mean(changes % 2) < 0.85:
        return None
    # Restrict the fit to two or more identical symbols on each side of
    # an edge. Neighbouring transitions distort isolated short marks.
    edges = changes[(changes > 0) & (changes < count - 2)]
    edges = edges[(signs[edges - 1] == signs[edges]) & (signs[edges + 1] == signs[edges + 2])]
    if len(edges) < 8:
        return None
    axis = np.linspace(-1, 1, 49)
    locations = centres[edges, None] + period * (0.5 + axis)
    traces = np.interp(locations, grid, frequency) * signs[edges + 1, None]
    profile = np.median(traces, axis=0)
    if np.mean(np.abs(traces - profile)) > 0.36:
        return None
    widths = np.arange(0.04, 0.53, 0.01)
    models = erf(axis / (np.sqrt(2) * widths[:, None]))
    errors = np.mean((models - profile) ** 2, axis=1)
    best = np.argmin(errors)
    if errors[best] > 0.018:
        return None
    # A multitone FM waveform can have the same line spacing and even
    # similar isolated edges. Check that the inferred signs also predict
    # the *other* symbols, including short runs affected by both neighbours.
    sigma = widths[best]
    offsets = np.array([-0.25, 0.0, 0.25])
    observed = np.interp(centres[1:-1, None] + period * offsets, grid, frequency)
    # Repeating data can put coherent lines at 1.5 times the clock.
    # Sharp transitions should fall at symbol boundaries. A substantial
    # fraction crossing inside the middle half contradicts this grid.
    if sigma < 0.2 and np.sum(observed[:, 0] * observed[:, 2] < -0.1) > 0.18 * len(changes):
        return None
    left = 0.5 * (1 - erf((0.5 + offsets) / (np.sqrt(2) * sigma)))
    right = left[::-1]
    expected = (
        signs[:-2, None] * left + signs[1:-1, None] * (1 - left - right) + signs[2:, None] * right
    )
    if np.mean(abs(observed - expected)) > 0.23:
        return None
    return float(sigma), _repeated_tone_scale(*timing)


def _repeated_tone_scale(signs, centres, frequency, period):
    """Cross-check line-derived deviation when a repeating pattern creates spectral lines."""
    # Require at least three cycles with nearly identical symbol decisions.
    count = len(signs)
    lags = np.arange(2, count // 3 + 1)
    matches = np.correlate(signs, signs, "full")[count - 1 + lags]
    if not np.any(matches > 0.9 * (count - lags)):
        return None

    # Prefer the middle of three matching symbols to avoid rounded edges.
    # Some payloads only have pairs for one polarity. In that case use
    # pair midpoints for both levels so their separation cancels DC bias.
    grid = np.arange(len(frequency))
    pairs = signs[:-1] == signs[1:]
    flat = pairs[:-1] & pairs[1:]
    levels = np.interp(centres[1:-1], grid, frequency)
    high = levels[flat & (signs[1:-1] > 0)]
    low = levels[flat & (signs[1:-1] < 0)]
    if min(len(high), len(low)) < 12:
        levels = np.interp(centres[:-1] + period / 2, grid, frequency)
        high = levels[pairs & (signs[:-1] > 0)]
        low = levels[pairs & (signs[:-1] < 0)]
    if min(len(high), len(low)) < 12:
        return None
    scale = (high.mean() - low.mean()) / 2
    error = np.sqrt(high.var() / len(high) + low.var() / len(low)) / 2
    if abs(scale - 1) > max(0.05, 3 * error):
        return float(scale)
    return None


def _remove_linear_drift(channel, rate, bandwidth):
    """Track a common drift of both squared FSK lines in four short intervals."""
    n = len(channel)
    length = n // 4
    if length / rate < 0.06 or bandwidth * length / rate < 48:
        return channel
    chunks = channel[: 4 * length].reshape(4, length)
    frequencies = np.fft.fftfreq(4 * length, 1 / rate)
    amplitudes = np.abs(np.fft.fft(chunks**2, 4 * length, axis=1))
    energy = np.sum(np.abs(chunks) ** 2, axis=1)
    lines = []
    for sign in (-1, 1):
        bins = np.flatnonzero(
            (sign * frequencies > 0.2 * bandwidth) & (sign * frequencies < 1.2 * bandwidth)
        )
        peaks = bins[np.argmax(amplitudes[:, bins], axis=1)]
        if np.any(amplitudes[np.arange(4), peaks] < 0.17 * energy):
            return channel
        lines.append(frequencies[peaks])
    # The separation must stay fixed. Each line moves twice as fast
    # as the carrier because we squared the samples.
    if np.ptp(lines[1] - lines[0]) > rate / length:
        return channel
    times = (np.arange(4) - 1.5) * length / rate
    centres = (lines[0] + lines[1]) / 4
    slope = np.dot(times, centres) / np.dot(times, times)
    if abs(slope) * (n / rate) ** 2 < 0.5:
        return channel
    t = (np.arange(n) - n / 2) / rate
    return channel * np.exp(-1j * np.pi * slope * t * t)


def coherent_fsk(channel, rate, bandwidth, span):
    """Check continuous phase binary FSK with modulation index 1/2 or 1."""
    # Squaring makes each complete symbol advance the phase by an odd
    # or even multiple of pi, regardless of the sign of the deviation.
    # The two coherent lines give the spacing and residual carrier offset.
    channel = _remove_linear_drift(channel, rate, bandwidth)
    n = len(channel)
    freq = np.fft.fftfreq(4 * n, 1 / rate)
    power = np.abs(np.fft.fft(channel**2, 4 * n)) / np.sum(np.abs(channel) ** 2)
    lines = []
    for direction in (-1, 1):
        mask = (direction * freq > 0.2 * bandwidth) & (direction * freq < 1.2 * bandwidth)
        candidates = np.flatnonzero(mask)
        if not len(candidates):
            return None
        peak = candidates[np.argmax(power[mask])]
        if power[peak] < 0.19:
            return None
        # Refine the clock between FFT bins to avoid accumulating timing
        # error over hundreds of symbols.
        a, b, c = power[peak - 1], power[peak], power[(peak + 1) % len(freq)]
        curvature = 2 * b - a - c
        if curvature <= 0:
            return None
        fraction = (c - a) / (2 * curvature)
        if abs(fraction) > 0.5:
            return None
        lines.append(freq[peak] + fraction * rate / (4 * n))
    # Pure audio tones also generate paired lines, but the original FM
    # spectrum is concentrated in a few bins rather than a random payload.
    transform = np.fft.fft(channel)
    spectrum = np.abs(transform) ** 2
    if np.partition(spectrum, -24)[-24:].sum() > 0.72 * spectrum.sum():
        return None
    spacing = lines[1] - lines[0]
    deviation = spacing / 4
    centre = sum(lines) / 4
    if abs(centre) > 0.5 * deviation:
        return None
    bins = np.fft.fftfreq(n, 1 / rate)
    for index in (0.5, 1.0):
        clock = 2 * deviation / index
        period = rate / clock
        if period < 8:
            continue
        # Limit excess noise before phase differencing. The two clock
        # hypotheses need different bandwidths for the same line spacing.
        filtered = channel
        if span > 3.25 * clock:
            filtered = np.fft.ifft(np.where(np.abs(bins - centre) <= 1.625 * clock, transform, 0))
        lag = max(1, round(rate * 0.35 / spacing))
        phase = np.angle(filtered[lag:] * filtered[:-lag].conj())
        normalized = (phase * rate / (2 * np.pi * lag) - centre) / deviation
        fit = _transition_fit(normalized, period)
        if fit is None:
            continue
        width, scale = fit
        mode = "fsk"
        if (span >= 3.9 * clock and width > 0.16) or (span >= 2.9 * clock and width > 0.22):
            mode = "gmsk" if index == 0.5 and scale is None else "gfsk"
        if scale is not None:
            deviation *= scale
        return mode, float(clock), float(deviation), width
    return None


def pulse_shaped_psk(channel, rate, bandwidth, order):
    """Resolve pulse-shaped PSK through its cyclic clock and carrier lines."""
    # A root-raised-cosine pulse has overlapping tails. Normalizing the
    # envelope first discards the well-defined phase of the strong samples.
    n = len(channel)
    transform_size = 4 * n
    step = rate / transform_size
    width = int(0.15 * order * bandwidth / step)
    # A wide VFO includes noise that can dominate higher moments even
    # when the integrated SNR inside the occupied band is adequate.
    bins = np.fft.fftfreq(n, 1 / rate)
    channel = np.fft.ifft(np.where(abs(bins) < 0.75 * bandwidth, np.fft.fft(channel), 0))
    powered = channel**order
    line = np.abs(np.fft.fft(powered, transform_size))
    locations = np.arange(-width, width + 1)
    peak = locations[line[locations].argmax()]
    if line[peak] < 0.46 * np.sum(abs(powered)):
        return None

    # Clock lines on I and Q reinforce in the power for simultaneous
    # symbols. Half-symbol staggering cancels them in the power and
    # reinforces them in the complex square at +/- the symbol rate.
    first = max(4 * 32, round(0.25 * bandwidth / step))
    last = min(n, round(1.1 * bandwidth / step))
    if first >= last:
        return None
    energy = np.abs(channel) ** 2
    common = np.abs(np.fft.rfft(energy, transform_size))[first:last] / energy.sum()
    clock = None
    if order == 4:
        shift = round(peak / 2)
        squared = np.abs(np.fft.fft(channel**2, transform_size)) / energy.sum()
        indices = np.arange(first, last)
        paired = np.minimum(squared[shift + indices], squared[shift - indices])
        if paired.max() > max(0.035, 5 * np.median(paired), 1.4 * common.max()):
            clock = float((first + paired.argmax()) * step)
    mode = "oqpsk" if clock else ("bpsk" if order == 2 else "qpsk")
    if clock is None:
        if common.max() < max(0.035, 5 * np.median(common)):
            return None
        clock = float((first + common.argmax()) * step)

    # The middle half of the energy in a Nyquist-shaped signal spans
    # approximately half a symbol rate. A repeated pattern can put
    # more power at twice the clock than at the fundamental.
    power = np.fft.fftshift(abs(np.fft.fft(channel)) ** 2)
    cumulative = np.cumsum(power)
    low, high = np.searchsorted(cumulative, cumulative[-1] * np.array([0.25, 0.75]))
    if power.max() >= 0.1 * cumulative[-1]:
        return None
    spread = (high - low) * rate / n
    if mode != "oqpsk" and spread < 0.37 * clock:
        middle = round(clock / (2 * step)) - first
        if middle < 2:
            return None
        fundamental = common[middle - 2 : middle + 3]
        if fundamental.max() < max(0.035, 5 * np.median(common), 0.25 * common.max()):
            return None
        clock = float((first + middle - 2 + fundamental.argmax()) * step)
    if 0.37 * clock < spread < 0.72 * clock:
        return mode, clock
    return None
