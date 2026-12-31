# Manual VFO signal identification experiment

The offline tool measures one selected channel in a local SigMF pair. Run it
from the backend directory with the project virtual environment.

```sh
./venv/bin/python -m tools.identifysignal recording.sigmf-meta \
    --frequency 1537526000 --span 12000 --start 0
```

Use the absolute VFO frequency and full search width in Hz. Start is a sample
index. Choose a span that contains one complete signal and leaves another half
span of clear spectrum on each side for estimating noise. Each snapshot ends
before a capture change or Ground Station gap marker.
For spans up to 100 kHz at 2 MS/s or higher, the reader translates the
selected channel and low-pass filters before decimating by an integer
factor of up to eight. It reads up to 1,048,576 times that factor in raw
samples. The reported sample count is after decimation. Analysis needs
at least 32,768 samples and 64 FFT bins across the search width. Use a narrower sample rate for very narrow channels.

For speech pauses, add `--snapshots 5` to allow up to five consecutive
snapshots. The first clear mode returns immediately. After an inconclusive
detection or a carrier, two later snapshots must independently identify
narrow FM. A lost signal, a competing mode, a shift over 500 Hz from the
initial centroid, a gap or a retune ends the retry. Only full subsequent
snapshots are considered. A successful retry reports measurements from
the confirming snapshot, its zero-based `snapshot_index` and a
`supporting_snapshots` count of two. This does not relabel earlier silence.
Live callers can pass consecutive blocks from one tuning to `analyze_sequence`.
If the first detection has no candidate, the analyzer can join two equal
contiguous blocks of up to 524,288 samples each and repeat the analysis.
Both blocks and the combined observation must pass the signal, tuning and
timing checks. A successful extension reports NFM with the combined sample
count, `snapshot_index` zero and `supporting_snapshots` two. These blocks
form one observation. If the join is still inconclusive, the analyzer
checks a block centered on the boundary for contradictory evidence before
accepting later voice votes. DCS during a pause can itself resemble FSK.
A narrow FSK result on that middle block allows retries only if its width
is below 2.5 kHz, at most 10% wider than the first block, and over 85%
of the modulation power below 3 kHz lies below 300 Hz. This does not
identify a DCS code or count as voice. A burst can still be missed if the first block
or the join already qualifies as NFM. A clear carrier still needs two later confirmations.
Do not feed overlapping blocks or blocks separated by a gap. The SigMF
reader already requests full-size blocks, so it uses the ordinary retry.
For narrow channels, filter and decimate high-rate live IQ to about 1 MS/s
first. The analyzer uses at most 1,048,576 samples per block and withholds
NFM on blocks shorter than 240 ms. On these short captures, WFM requires
a 19 kHz pilot in all three windows or across the filtered capture.
A short mono FM transmission can remain unidentified.

## Reading a result

- A positive offset places the estimated power centroid above the selected VFO.
  Asymmetric modulation and adjacent signals can move the centroid away from
  the true carrier.
- Bandwidth covers the central 99% of the estimated excess power in bins above
  twice the local noise floor. Weak sidebands can be missed. Resolution limits
  the reported width of a pure tone.
- SNR compares net signal power with estimated noise across that width. Peak
  above noise compares the strongest bin with nearby noise. Neither measures
  calibrated antenna power.
- A detected signal can have a null candidate. Most hints require 12 dB
  estimated SNR. Between 7 and 12 dB, PSK and Bell 202 hints require a
  consistent clock as well as waveform evidence. At 10 to 12 dB, wide FM
  requires a 19 kHz pilot in all three windows and omits deviation. The chirp detector checks
  for a preamble before applying a peak threshold. No confidence percentages
  are calibrated.
- A clipped result means significant power touches an edge. Recenter or widen
  the search. A no-signal result means no peak passed the detection threshold.
  An uncertain result means isolated peaks rose above the threshold but the
  estimated signal power across their span fell below the noise power.
  Removing receiver DC can also hide a real carrier exactly at the SDR centre.
  Offset the receiver tuning while keeping the VFO on the signal to check.

## Timing and frequency swing

The analyzer checks three separated windows, extending the observation time
for narrow signals before filtering and decimating. It withholds a parameter
when the windows disagree, even when they agree on the modulation family.
At low input rates a short spectrum segment may not cover enough speech.
When decimation is unavailable, the analyzer checks the original windows
first. This preserves PSK carrier lines that Doppler drift can smear in
longer observations. If a vote is missing, indicates possible timing or
suggests NFM, it can use up to four times as many samples for each vote,
retaining three disjoint windows. The spectrum resolution and measured
SNR stay unchanged.

- For FSK, BPSK and QPSK, `baud_rate` estimates symbols per second from the
  periodic timing of transitions. QPSK carries two bits per symbol. A repeating
  pattern can make a harmonic look like the clock. Short or unchanging data
  may provide no usable timing line. For BPSK and QPSK, if clocks differ
  by factors of two or three, the lower rate must also have a strong timing
  line in every window that reported a harmonic. Otherwise baud stays unset.
  Even unanimous estimates can select a second or third harmonic. The
  analyzer compares complex samples one apparent symbol apart. All three
  windows must show a strong transition line at the same lower rate.
  Conversely, paired idle symbols can hide the faster data clock. Restoring
  twice the rate requires phase changes on both odd and even boundaries
  in each window and runs of four consecutive transitions in at least
  two windows. Two unrelated rates can produce changes on both parities
  without sustained changes a single fast symbol apart. The analyzer
  also checks the initial QPSK clock for a complete absence of adjacent
  changes when it can resolve the edges in all three windows.
  With shaped pulses, the analyzer also checks the spread
  of amplitudes at estimated symbol centers in 48-symbol blocks. Repeated
  switches between a clear eye and large scatter can indicate changing
  rates. Fades and gaps can also change the scatter. When checking
  an established clock, the analyzer looks for a second power line that
  takes over in 40-symbol blocks in at least two observation windows.
  A rate change confined to one window or involving rectangular pulses
  can still produce a single rate for a mixed capture. Analyze each
  uninterrupted transmission separately when checking such a result.
  Concentrated spectral lines and a poorly defined eye can also mean
  that the estimated timing is
  a harmonic of a repeating idle word. The analyzer then withholds the
  apparent BPSK label or the QPSK rate. A strong competing clock
  within the occupied main lobe can also invalidate a slower rate.
  Paired symbols with occasional unpaired data can look like a slower
  clock. The analyzer compares lines at the reported and doubled rates
  with energy near the first spectral null and sidelobe of a rectangular
  pulse. Conflicting evidence can withhold the rate while preserving
  the mode. Receiver filtering can change this comparison.
  When the symbol centers are clear, repeated quarter
  turns can distinguish QPSK from BPSK. The fourth power of differential
  π/4 modulation can produce a pair of strong spectral lines spaced one
  symbol rate apart. This evidence vetoes an ordinary PSK recommendation.
  Weak timing or pulse shaping can hide that distinction.
  If envelope timing is weak or appears much too fast, a separate check
  looks for recurring changes in the complex samples. It checks both
  odd and even symbol boundaries throughout each voting window. A source
  that transmits every symbol twice can be indistinguishable from one
  transmitting at half the rate. Treat the measured clock as a hypothesis
  until framing or a decoder confirms the actual symbol rate.
- For binary FSK, `deviation_hz` is half the measured spacing of the two
  frequency states. Pulse shaping can reduce the apparent spacing. Low
  frequency hum with a second and possibly a third harmonic can mimic
  two states. Rejecting that pattern can also hide repeating FSK words
  such as `100` and `110`.
  When the occupied width is more than twice the estimated baud
  rate, the analyzer checks for short states and transitions that
  repeatedly miss the proposed symbol boundaries. It
  can recover a faster clock from repeated runs of consistent length.
  An ambiguous set of short runs leaves the settings unset. Longer
  runs can establish the tone spacing even if the clock is uncertain. A pattern
  like `1100` alone cannot distinguish paired bits from a slower `10`.
  In continuous serial traffic with fractional stop bits, a harmonic
  of the character rate can be mistaken for a slightly slower symbol
  rate. The analyzer corrects this only when all three windows support
  the faster rate. It checks single-symbol durations, improved alignment
  with whole symbols, and evidence of fractional runs. It does not
  determine the character format or the number of stop bits.
- For FM, `deviation_hz` is half the range between the 0.5th and 99.5th
  percentiles of instantaneous frequency. This describes the sampled audio.
  For three direct NFM votes and an estimated SNR of at least 15 dB, the
  analyzer measures the filtered snapshot including gaps between votes.
  A local envelope check excludes dropouts and beating carriers while
  retaining loud passages. At least half of the phase measurements must
  survive. A 3.3 kHz audio filter reduces noise bias on narrow signals.
  On a steady narrow signal with no dropouts, if one tone at or below
  300 Hz accounts for over 90% of the filtered audio power, the analyzer
  estimates peak deviation from that tone's power to reduce noise bias.
  Drift and noise can still inflate small swings. Speech recovery and
  pauses do not supply a deviation. Quiet audio can make a wideband station appear narrow.
  The analyzer leaves intermediate widths unclassified. Stereo capability
  and maximum transmitter deviation require separate evidence.
- For conventional AM, the carrier is tracked over short intervals. A
  local 10 ms average is removed to suppress slow propagation fades.
  Below 250 Hz occupied width the average extends to 20 ms. From 40 Hz
  up to but excluding 100 Hz, it extends to 40 ms to preserve slow
  modulation. Narrower signals retain the 20 ms fade check. Variation
  must be stronger along the carrier phase than perpendicular to it. A pair
  of unequal carriers can produce a similar envelope but fails this test.

For an initial live check, record a strong local FM station away from the
receiver centre, then an empty comparison channel at the same gain. Start
with a 220000 Hz search width for wideband FM or 24000 Hz for narrowband FM.
Use a single isolated channel with enough room on both sides for noise.
For weather radio occupying about 8 kHz, try a 16 kHz span if the wider
search detects the signal but leaves the mode blank.

## Adaptive narrow FM analysis

When the original channel has FM-like frequency changes but an unstable
envelope, the analyzer can retry an unclassified window at two narrower
widths. This applies to occupied widths from 3.5 to 18 kHz at an estimated
SNR of at least 12 dB. A sideband hint prevents this retry.

Each filter is centered on the power centroid. Its radius is 1.75 or 1.4
times the distance to the farther occupied edge. Both filters must fit
inside the selected channel and both must independently return narrow FM.
The filtered windows still count as a single vote. The VFO, reported
occupied bandwidth, offset and SNR stay unchanged. This step runs only
for narrow FM and never retunes the receiver.

Four-level digital signals can resemble voice after pulse shaping. The
analyzer checks both narrow and wide FM candidates for symbol timing.
It clips the strongest 1% of transition energy and searches for narrow
lines up to 1.5 times the occupied bandwidth. A high symbol rate can sit
above that width when the frequency deviation is small. The extra search
skips wide FM windows with a stereo pilot. For changing audio levels the
search stops at the occupied width unless the signal has steady bursts
separated by quiet carrier. This reduces false vetoes from sampling clocks
in speech. There is no exclusion for any particular station frequency.

The check compares phase across eight blocks. A strong line on a steady
signal can veto FM in a single window, even if the other two contain
speech. For weaker evidence or sustained musical notes, the clock must
repeat within 0.1% or half a frequency bin, whichever is larger.
For a steady signal with several strong harmonics, noise can change
which peak is strongest between windows. Among the three peaks tested
in each search band, the analyzer prefers a peak within half a bin
of a previous clock if it passes the same strength and phase checks.
This check does not establish the data rate or protocol.

A repeating three-symbol pattern at 2400 or 4800 baud can become a
single tone after pulse shaping. When all three windows show only the
same peak near 800 or 1600 Hz, the analyzer withholds NFM without
claiming a digital clock. The tolerance of at most 10 Hz applies to
the FFT bin center. A nearby audio tone can fall in that bin. Other
symbol rates can still resemble genuine tones.

The analyzer also checks windows of at least 75 ms for steady frequency
changes with low kurtosis, no dominant tone and energy spread across
20–250 Hz. This helps distinguish shaped data from clipped, high-pass
filtered audio. For narrow data, it averages level changes over longer
intervals. Strong correlation at speech pitch periods can distinguish
clipped audio from random symbols. One such window can veto NFM below 800 ms of observation.
Longer captures require two voting windows or one intervening window
with a stricter correlation limit. Repeating data can have pitch-like
correlation and still be mistaken for voiced audio. In ambiguous cases,
`ambiguous_fm` prevents a later speech block from overriding the
uncertainty. This can also withhold NFM on sustained music.

For widths from 1.2 to 3.5 kHz, the search extends down to one quarter
of the occupied bandwidth. For possible NFM, a separate check looks for a 4800 Hz clock
in overlapping 80 ms blocks, advancing by 20 ms. It compares power and
kurtosis at eight phases across each symbol. Consistent timing in both
halves of a block can veto voice even when the rest is speech. This can
also catch a harmonic of 2400 baud audio FSK. If the three voting
windows leave gaps, additional overlapping windows check for burst timing
and steady data-like modulation. They can withhold NFM but cannot add voice votes. Bursts shorter
than one block, other rates and signals outside the burst detector's
3.5 to 16 kHz occupied bandwidth range can still be missed. Variation in audio level helps distinguish a periodic component
in speech from a data clock. These tests cannot identify a specific
digital protocol. A result with `digital_timing` set withholds the mode
and stops retries. It is not a baud estimate or a decoder recommendation.

When a window remains unclassified, a separate speech check can support
narrow FM on signals occupying 3.5 to 14 kHz with at least 12 dB estimated
SNR and 160 ms per window. It smooths demodulated audio and measures
periodicity in 32 ms blocks, normalizing each lag by the energy of the
overlapping samples. Below 15 dB all three windows must contain
repeated pitch evidence. At 15 dB or higher at least two must contain pitch
evidence, with changes in both period and level across the snapshot.
Slow fades can pass the speech check if the 10 ms average envelope stays
above 20% of the window mean and its normalized fluctuations stay below
12% standard deviation. A dropout or a competing mode at the selected or tested narrower widths
blocks this recovery. A speech-based hint omits deviation. No speech is
transcribed or retained by the detector.

## Waveform checks and limits

- For a possible keyed carrier, the detector first measures amplitude
  every 2 ms. If that fails, it combines four successive complex estimates
  with phase correction. This 8 ms average still advances by 2 ms. Marks
  and spaces must each last at least 16 ms on this second pass.
  Both passes compare power over shorter intervals during apparent
  marks and spaces. A second FSK tone can vanish from the coherent
  average while remaining visible in the wider power measurement.
  If the detector cannot identify keying, persistent amplitude changes
  across an 8 ms interval can still rule out a steady carrier. A deep
  fade can have the same effect.
- Binary FSK uses a median transition profile from aligned rising and falling
  edges. A GFSK hint requires a fit to a Gaussian-shaped step. A GMSK hint
  also requires a modulation index close to 0.5. Narrow filters can round
  edges. Use a span of at least four times the symbol rate when possible.
  For continuous phase signals at index 0.5 or 1, the analyzer also checks
  paired lines in squared IQ and compensates for common linear drift.
  With a span of at least four symbol rates, two GFSK votes can resolve
  a borderline third FSK vote if all three fitted transition widths are
  at least 0.15 symbol periods and differ by at most 0.05 periods.
  A power ripple at the symbol clock suggests receiver filtering after
  modulation. The analyzer then keeps the generic FSK hint, rate and
  deviation. A filter that leaves no measurable ripple can still mimic
  Gaussian shaping. The analyzer
  uses the inferred symbols to predict short runs as a check against audio
  tones. Repeating data can produce the same line spacing as GMSK at a
  different frequency deviation. When the symbol pattern repeats at
  least three times, the analyzer checks the separation of the settled
  tones against the inferred deviation. A reliable mismatch rules out
  GMSK. Short runs or noisy symbols can leave too little evidence to
  make this check. Other modulation indices use the general frequency detector.
  Ambiguous subtypes fall back to the FSK family. See the
  [GMSK pulse and modulation index equations](https://www.mathworks.com/help/comm/ref/comm.gmskmodulator-system-object.html).
- OQPSK recognition checks the phase steps and alternating axes of staggered
  transitions. That independent check can confirm a weaker clock when the
  staggered transitions produce shallow envelope dips. Its reported symbol
  rate is half the edge clock. Filtered
  PSK also uses cyclic timing evidence in power or complex squared samples.
  The clock check excludes excess noise outside the estimated occupied
  band. If the strongest timing line implies too narrow a spectrum for
  that clock, a separate peak at half the rate must pass the same checks.
  This guards against reporting a strong harmonic as the symbol rate.
  Too few transitions can obscure the distinction. See
  [Offset QPSK timing](https://www.mathworks.com/help/comm/ug/phase-modulation.html).
- AFSK currently covers [Bell 202 over FM](https://wiki.sral.fi/wiki/APRS-AX.25.en/).
  The discriminator audio must alternate between 1200 Hz and 2200 Hz with
  timing evidence for 1200 baud. Adjacent repeated symbols must fit both
  expected tones better than nearby alternatives, including 1300 Hz
  and 2100 Hz. A short packet can veto FM without enough
  evidence for a full AFSK hint. This alone cannot establish APRS framing.
- A LoRa hint requires repeated upchirps followed by a direction reversal
  at the same spreading factor. The search covers SF7 through SF12 with
  the decoder’s ten nominal bandwidths from 7.8 to 500 kHz. Choose a span
  of at least one and less than two times the expected bandwidth. Include
  the preamble. If five or more strong peaks fail to form a run, the
  detector retries half a symbol later to reduce boundary effects. It
  reports the nominal chirp bandwidth and uses the exact physical
  chip rate for symbol timing. It leaves occupied bandwidth, offset and SNR
  unset. Inverted preambles and payload
  alone are outside this search. See [Knight on dechirping and the LoRa
  preamble](https://mcfp.felk.cvut.cz/publicDatasets/pocorgtfo/contents/articles/13-07.pdf).
- For a known suppressed carrier, set the VFO to that frequency, use a span
  of at least 7000 Hz and pass `--vfo-is-carrier`. The separate
  `sideband_hint` describes which side contains voice-band energy. A nearby
  unrelated signal can give the same result. Never use the energy centroid
  as a suppressed carrier estimate. See [ARRL on SSB tuning](https://www.arrl.org/files/file/General%2520Class%2520License%2520Manual/About-SSB-Silver-QST.pdf).

## Weak-signal measurements

The table gives the lowest tested input SNR with at least 29 correct
labels out of 32 at that point and at every higher point tested for
that waveform. This is an empirical screening criterion. It does not
guarantee 90% accuracy on new signals. Misses include withheld labels.

The local test added complex white Gaussian noise to the same IQ at
each step. Each row used 32 seeds with carrier offsets within 150 Hz.
Input SNR compares waveform power with noise integrated over the fixed
reference width below. The analyzer estimates its own occupied width,
so its reported SNR can differ substantially, especially for carriers.
Use these measurements for comparisons within each row. The detector
does not use this table as a set of cutoffs.

| Waveform | Reference width | Input SNR | Correct at that point |
| --- | ---: | ---: | ---: |
| Steady carrier | 500 Hz | 3 dB | 32/32 |
| Morse timing, fixed pattern | 500 Hz | 6 dB | 32/32 |
| Equal OOK pulses | 500 Hz | 12 dB | 32/32 |
| AM tone, 60% modulation | 6 kHz | 12 dB | 32/32 |
| NFM speech | 12.5 kHz | 15 dB | 30/32 |
| WFM tone with pilot | 200 kHz | 12 dB | 32/32 |
| BPSK | 4.8 kHz | 9 dB | 32/32 |
| QPSK | 4.8 kHz | 12 dB | 32/32 |
| Offset QPSK | 4.8 kHz | 21 dB | 32/32 |
| Binary FSK | 4.8 kHz | 18 dB | 32/32 |
| MSK identified as generic FSK | 4.8 kHz | 21 dB | 32/32 |
| Gaussian FSK | 4.8 kHz | 18 dB | 32/32 |
| GMSK | 4.8 kHz | 21 dB | 32/32 |
| Bell 202 over FM | 12.5 kHz | 18 dB | 32/32 |
| LoRa SF9 preamble | 125 kHz | −6 dB | 32/32 |

PSK used rectangular pulses. PSK and direct FSK used 2400 baud,
Bell 202 used 1200 baud and the LoRa test used active preamble power.
Speech used seven synthesized voices. All 32 noise-only controls
returned no mode. At 3 dB, none of the fixed Morse patterns received a
CW label. In a separate test with random letters, speeds of
12–45 words per minute and either zero or 12% timing jitter, only 21
of 40 cases at 9 dB and 20 of 40 at 30 dB received a CW label. A short
excerpt may lack enough complete marks or spaces to establish Morse.

The table scores labels only. For matching labels the local benchmark
reports missing settings separately. It checks estimated baud within 2%,
deviation within 25% of the clean waveform's percentile swing, and exact
LoRa spreading factor and chirp bandwidth. At 18 dB all 32 rectangular
QPSK labels were correct and all 32 baud estimates were within 2%. Leave missing
values unset. In a separate control with root-raised-cosine shaping
(roll-off 0.35 or 0.5), all 40 offset QPSK samples at 4800 baud were
recognized at 12 dB. Pulse shape can substantially change the result.

Receive-only RSP1A checks added noise to 12 one-second weather-radio samples at
162.400 MHz. The analyzer labeled 9 original samples, 7 at 15 dB and
3 at 12 dB as NFM. Speech pauses, filtering and interference limit
how well a synthetic threshold predicts live reception.

## Reproducing the synthetic trial

Run `./venv/bin/python -m tests.waveformtrial` from the backend directory.
The trial uses 24 examples per class with varying rate, offset, drift,
noise and span. The sources share generators with the unit tests.
These results measure regression coverage. Field accuracy remains uncalibrated.

| Source | Matching output | Family only | No mode |
| --- | ---: | ---: | ---: |
| FSK | 24 | 0 | 0 |
| MSK | 0 | 24 | 0 |
| GFSK | 18 | 6 | 0 |
| GMSK | 24 | 0 | 0 |
| QPSK | 24 | 0 | 0 |
| OQPSK | 24 | 0 | 0 |
| Bell 202 AFSK | 24 | 0 | 0 |
| NFM | 24 | 0 | 0 |

All 24 noise examples returned no signal. MSK is deliberately reported as
FSK. This trial excludes sideband and LoRa cases, which have separate unit
tests. Validate on independently labeled receiver recordings before using
a hint to select settings.

For a second generator, run `python -m tests.gaussiantrial` in a backend
environment with GNU Radio. The flowgraph uses a vector sink in memory.
The 72 cases vary Gaussian BT (0.3, 0.4 and 0.5), rate (2400, 4800 and
9600 baud), offset, drift, channel span and noise. The test uses index
0.5 for GMSK and 1 for GFSK. It reports a parameter error when a correct
mode or family has a baud error above 2% or a deviation error above 10%.
This does not cover arbitrary GFSK indices, real propagation or every
filter in a hardware receiver.

In the independent generator run, all 36 GMSK and 36 GFSK examples
matched their subtypes and met both parameter tolerances. This result
only covers the two modulation indices and three BT values above.
The general trial still returned generic FSK for six GFSK examples.
Use a wider search span when the receive filter could dominate the
measured transition shape.

## Recorded-signal checks

Two [recorded regression fixtures](../tests/fixtures/lora/README.md) also
provide independent LoRa references. The analyzer found SF8 at 125 kHz in
the KOSAR excerpt and SF12 at nominal 10.4 kHz in the narrowband excerpt.
The latter uses a chip rate of 125000/12 Hz. Both tests use the complete
prepared excerpts at their documented centre frequencies. Neither test
identifies the transmitter or verifies live reception.

### Inmarsat-C reference channel

A local outdoor recording with a 960 kS/s sample rate and a 1537.5 MHz
receiver centre contains the Atlantic West reference channel at 1537.700 MHz.
The separate Inmarsat receiver identifies the expected modulation as BPSK at
1200 symbols/s. Only signal measurements were made here.

After development on a set of 24 snapshots, a further 48 non-overlapping
snapshots from the same recording were tested with VFO offsets of -1250,
0 and +1250 Hz from the reference and search widths of 8, 10, 12 and 14 kHz.
All 48 returned BPSK, with clock estimates of 1199.71 to 1200.44 baud.
Two separate comparison recordings each returned no signal for 24 checks
at the corresponding offset from their receiver centres. The earlier peak
at 1537.526 MHz is a different signal and remains unidentified.

The 48 snapshots test repeatability on one transmission. They share the
same antenna, receiver and recording conditions. No raw receiver data
is included in this change. To repeat a single measurement locally, run
the offline tool with `--frequency 1537700000 --span 10000`.

### Broadcast FM

The revised analyzer also classified 23 of 24 windows of 524288 samples from
four pre-existing local broadcast recordings as wide FM. It declined one
and assigned no other mode. These windows were taken at 14-second intervals
starting two seconds into each recording, with a 220 kHz search width at
1.024 MS/s. A separate pass using exactly half a second every five seconds
starting at one second returned wide FM in 104 of 108 windows and declined
four. Both passes use the same recordings.

Three live RTL-SDR runs used a 220 kHz span on three broadcast stations and
a 24 kHz span on one narrow FM weather station. Each snapshot contained
1048576 samples at 1.024 MS/s. Offsets are VFO minus receiver centre.

| Wide / narrow offset (kHz) | Wide FM recognized | Narrow FM recognized |
| --- | ---: | ---: |
| +250 / +100 | 24/24 | 8/8 |
| -250 / -100 | 14/15 | 3/5 |
| +200 / +150 | 18/18 | 1/6 |

The first two runs informed the pilot checks. The last used fresh samples.
All misses were detections without a mode. The narrow FM failures included
quiet intervals and unusually variable envelopes. Programme content and
reception changed between runs, so the offsets alone cannot explain the
differences. These are repeated observations of four stations.

### RSP1A comparison

The same antenna was moved to an SDRplay RSP1A. The driver rejected
1.024 MS/s, so each capture used 2.048 MS/s with a 1.536 MHz hardware
filter and polyphase decimation by two. The analyzer used the same snapshot
length, stations, spans and offsets as the RTL-SDR runs. Automatic gain
was off. RFGR was 7 for broadcast FM and 4 for weather radio, with IFGR 35
for both. Higher gain overloaded the broadcast band during setup.

| Wide / narrow offset (kHz) | Wide FM recognized | Narrow FM recognized |
| --- | ---: | ---: |
| +250 / +100 | 23/24 | 3/8 |
| -250 / -100 | 14/15 | 3/5 |
| +200 / +150 | 17/18 | 0/6 |

Every missed target was detected without a mode. Two nearby comparison
channels, 280 kHz below and 150 kHz above the weather station, produced
no mode labels across 38 snapshots. Their contents were not independently
verified. These sequential captures cannot rank receiver sensitivity.

Replaying the same 12 weather snapshots at different widths gave 1/12
narrow FM labels at 24 kHz, 10/12 at both 16 and 12 kHz, and 0/12 at
32 kHz. At 24 kHz the envelope check rejected windows that otherwise
matched narrow FM. On 18 fresh snapshots split equally across the three
offsets above, narrowing from 24 to 16 kHz improved recognition from 9/18
to 13/18, retaining all nine earlier labels. The channel 150 kHz above
the target produced no labels at 16 kHz in those 18 checks.

In a separate weak-signal check, only two of five broadcast snapshots
were classified before adding noise. Two received wide FM labels at
about 13 dB estimated SNR and none at 7 dB. Six synthetic noise-only
controls returned no signal. This small sample cannot establish a
receiver sensitivity threshold.

### Paired adaptive filter checks

For the adaptive narrow FM change, both versions processed identical
RSP1A samples from the weather channel at 162.400 MHz. Each run used a
24 kHz search width and equal numbers of snapshots at +100, -100 and
+150 kHz VFO offsets. The baseline omitted both the retry and the new
four-level timing check. The second run reused the unchanged chirp
preamble result for both versions.

| Run | Snapshots | Baseline narrow FM | Revised narrow FM | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | 30 | 7 | 7 | 1 | 1 |
| Second | 36 | 0 | 16 | 16 | 0 |

The revised analyzer withheld a mode for the remaining 43 snapshots.
Neither version assigned a mode on nine nearby comparison snapshots.
Recognition still varies substantially on this one station. A timing
line near 7967 Hz coincided with a lost identification in the first
run. Its origin is unknown.

In separate synthetic checks, none of 120 four-level FSK cases received
a narrow FM label. Half used Gaussian smoothing. These are negative
controls for voice recognition, not a four-level FSK decoder.

### Speech check on weather radio

In a later paired run on 27 fresh RSP1A snapshots of the same station,
the adaptive analyzer without the speech check withheld every label.
With speech recovery it identified 7/9 at +100 kHz, 6/9 at -100 kHz and
7/9 at +150 kHz. The other seven snapshots remained unclassified. Both
versions withheld labels on all nine nearby comparisons. The preamble
check was shared between versions. This run covers one station and one
receiver, with no independent transcript of when speech was present.

Separate development captures showed the 7967 Hz line in squared
discriminator differences at all three offsets. There is no frequency
exception for this line. The speech check uses independent audio evidence.

### LimeSDR Mini comparison

The LimeSDR Mini used USB 3, LNAW, 2.048 MS/s, a 5 MHz hardware filter
and polyphase decimation to 1.024 MS/s. Gain was 45 dB for weather radio
and 24 dB for broadcast FM. Each snapshot held 1048576 complex samples
after decimation. The search spans were 24 kHz and 220 kHz respectively.
The antenna position stayed fixed. These runs used the speech check,
which was added after the earlier RTL-SDR and RSP1A comparisons.

| Wide / narrow offset (kHz) | Wide FM recognized | Narrow FM recognized | Narrow FM labels from speech recovery |
| --- | ---: | ---: | ---: |
| +250 / +100 | 24/24 | 7/8 | 2 |
| -250 / -100 | 15/15 | 0/5 | 0 |
| +200 / +150 | 17/18 | 3/6 | 2 |

All misses were detections with no mode assigned. The five weather
snapshots at -100 kHz had estimated SNRs of 12 to 16 dB. Neither of
the nearby channels produced a mode label in 18 comparison checks.
The sequential runs do not isolate the effects of receiver hardware,
tuning offset, speech content or changing reception.

Adding complex Gaussian noise to five further broadcast snapshots left
all five classified as wide FM at 13 to 14 dB estimated SNR. At 8 to
9 dB all five were detected without a label. Five noise-only controls
returned no signal. The same snapshots were reused at each noise level.

The squared discriminator differences showed a peak near 7966.5 Hz at
two offsets. A second check used fresh IQ, a seventh-order Butterworth
low-pass filter at 12 kHz and decimation to 64 kS/s. At all three offsets
the strongest bin within 12 Hz of 7967 Hz was 7967 Hz, 4.8 to 6.8 dB above
the local median. On the simultaneous comparison channel 280 kHz below
the station, the strongest bins were at other frequencies. This suggests
a connection to the received signal but does not establish the source.

### Longer observation on the LimeSDR Mini

On 30 new snapshots of the weather channel the original speech check
identified 20 and the revised one identified 21, retaining all earlier
matches. Neither labeled any of 15 nearby comparison snapshots.
Replaying the per-snapshot measurements in six disjoint groups of five
gave four immediate identifications. The remaining two groups reached
two confirmations on the third and fourth snapshots respectively.
All six groups were from the same station. This measures the benefit
of waiting through pauses, not accuracy across different stations.

For a separate weak-signal comparison, complex Gaussian noise was added
to 18 fresh snapshots, six per offset. Each noise component had a standard
deviation of 1.45 times the complex snapshot standard deviation. The
previous version withheld all 18 labels. The revised version identified
10 as narrow FM and withheld eight. These are simulated impairments on
recorded IQ and do not measure receiver sensitivity.

### FM false positives and speech tradeoffs

The independent review used generated IQ at 1.024 MS/s with 1048576
samples per snapshot. The continuous narrowband test used nominal SNRs
of 18 and 25 dB. Its 408 cases included shaped four-level signals and
Gaussian FSK with modulation indices of 0.35, 0.75 and 1.5. The same
cases informed development and verification.

| Input | Outcome with revised checks |
| --- | --- |
| 408 continuous FSK cases | 0 false narrow FM labels, down from 122 |
| 168 mixed speech and data captures | 0 narrow FM labels |
| 80 repeating four-level payloads | 0 narrow FM labels |
| 96 five-snapshot digital sequences | 0 narrow FM labels |
| 120 wide digital signals | 0 wide FM labels |
| 90 signals with other audio tone pairs | 0 Bell 202 labels |
| 336 synthesized speech cases | 325 narrow FM labels, previously 324 |
| 288 broadcast audio clips remodulated as narrow FM | 225 narrow FM labels, previously 230 |
| 112 pauses with CTCSS and 112 with DCS | 91 and 76 narrow FM labels respectively |
| 40 recorded broadcast FM windows | 39 wide FM labels |

A further 231 digital cases using a new seed and nominal SNRs of 14,
20 and 27 dB produced no narrow or wide FM labels. One audio MSK case
received a generic FSK hint. Withholding an analog label does not
establish the digital mode. The
tests did not verify over-the-air DMR or P25. The external review
fixtures are separate from the synthetic regression tests in this tree.

On the LimeSDR Mini, both versions recognized 31 of 36 weather snapshots
in a filtered development replay and 21 of 24 on fresh captures. The
fresh run used eight snapshots at each of the three earlier offsets.
Both versions left all six nearby comparison snapshots unlabeled.

On the HackRF One, the first run recognized 54 of 57 broadcast FM
snapshots across 92.5, 97.9 and 95.9 MHz. All three misses were on
97.9 MHz. None of 19 weather snapshots at 162.400 MHz received an NFM
label. Most were below 12 dB SNR. All 18 nearby comparison snapshots
remained unlabeled. The receiver used 2.048 MS/s, a 1.75 MHz filter,
16 dB LNA gain and 20 dB VGA gain with the RF amplifier and bias tee off.

Fresh weather captures at 8.192 MS/s yielded 6 of 15 NFM labels.
At offsets of +100, -100 and +150 kHz the counts were 0/5, 1/5 and
5/5 respectively. Both runs used 1.024 MS/s after decimation. Replaying
the 15 captures with a 16 kHz analysis span instead of 24 kHz gave the
same labels. Reception varied between runs, so these results cannot
isolate the effect of sample rate. The 7967 Hz line was too inconsistent
to evaluate the timing veto on this receiver.

### Short data bursts and weather radio follow-up

In offline mixtures of speech with synthetic C4FM, NXDN96-like 4FSK,
GFSK and audio FSK, the short-block check withheld NFM in all 108
snapshots. These included 72 where data occupied 35% or 70% of one
third of a snapshot. The reference speech and music results remained
110/112 and 89/96. A separate 168-case sample-rate sweep produced no
false NFM labels, including 24 synthetic P25-like cases. These tests
measure rejection of voice labels, not protocol identification.

The follow-up HackRF run used 162.400 MHz at +150 kHz, 8.192 MS/s
decimated to 1.024 MS/s and a 24 kHz span. The LNA stayed at 16 dB.
Each run began with two snapshots each at 20 and 26 dB VGA, then used
32 dB VGA. The RF amplifier and antenna power stayed off. No samples
reached the ADC rails. Replaying identical IQ gave these counts.

| Run | Snapshots | NFM before | NFM after |
| --- | ---: | ---: | ---: |
| Development | 16 | 10 | 12 |
| Fresh validation | 12 | 7 | 7 |

Two development snapshots recovered when the search above the occupied
width required steadier audio. One fresh snapshot still showed a strong
7967 Hz line on steady audio and triggered a timing veto. The other four
fresh misses remained unclassified. The fresh run provides no evidence
of a general improvement in weather reception.

### Weather radio observation length

For 162.400 MHz at a +150 kHz VFO offset and a 24 kHz span, the two
observation lengths below use identical start points at 512 kS/s.
Each receiver supplied four independent streams of six 1.024 s blocks.
The first five starts in each stream have a full second block available.
Successive long observations overlap, so these counts are descriptive.

| Receiver | 1.024 s | 2.048 s | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| HackRF One | 15/20 | 20/20 | 5 | 0 |
| RSP1A | 17/20 | 18/20 | 2 | 1 |

Both receivers left all 40 paired nearby comparisons per receiver
unclassified. They captured different portions of the broadcast.
A longer observation can include speech after a pause, but can also
move a voting window into silence. The results do not establish a
receiver ranking.

For a retry comparison, restrict starting points to those with three
consecutive 1.024 s blocks. The HackRF data above gave 12/16 with one
block, 16/16 with a single 2.048 s observation and 15/16 with up to
three blocks using the existing retry logic. A separate RSP1A run at
+100, -100 and +150 kHz gave 14/18, 17/18 and 17/18 respectively.
The two longer strategies missed different starts. One first block
had a timing veto that stopped retries even though the longer observation
assigned NFM. Keep that veto when using the retry path.

At this rate the three voting windows each cover 448 ms of a 2.048 s
snapshot. A synthetic 120 ms Gaussian FSK burst centered at 0.6 or
1.4 seconds previously fell entirely between them and allowed an NFM
label. The timing-only windows caught both bursts.

## Extending recognition and decoder matching

The signal analyzer owns the measurements and recognition rules. It can
identify modes even with no compatible decoder installed. A new waveform
requires a detector with positive and negative IQ tests. For example,
`vfos/keying.py` looks at the full snapshot for distinct on/off states.
Repeated pulses suggest OOK. A second tone that grows stronger during
the spaces can indicate unequal-power FSK, so the analyzer withholds the
on/off label. A rising receiver gain can also raise the level of a nearby
carrier during spaces. The test compensates for a rise in the noise floor.
The analyzer refines the mark frequency before testing the adjacent bin
without a taper. It allows longer symbol intervals for OOK candidates
than for Morse candidates to protect Morse with a weak key-up tone.
Very weak secondary tones and residual carriers can still be ambiguous.
CW requires short and long marks, intra-character gaps and longer gaps
consistent with Morse timing. For weak marks with a continuous phase
reference, the analyzer can integrate along the carrier phase. It checks
that the spaces resemble noise and the transitions are abrupt. A previous
failure of the power test still rules out this recovery. This
cannot establish message content. Other pulse trains can mimic that timing,
and short captures may miss it. There is no Morse demodulator or text decoder
in this change.

For windowed recognition, `agreeing_windows` counts supporting windows out of
three. A narrow FM hint can survive one pause if two windows agree and the
third concentrates over 90% of its power within 750 Hz of the same centre
(or two bins at coarser resolution). This allows close-in sidebands from
CTCSS tones and DCS codes. This result omits
deviation. Speech recovery also reports the number of supporting windows.
Other windowed hints require all three votes. A count is not a
probability. Whole-snapshot checks leave this field unset.

A decoder can optionally add a tuple to its existing `DecoderCapabilities`
declaration. For example, a hypothetical decoder restricted to a subset of
binary FSK could declare the following.

```python
signal_profiles=(
    SignalProfile("fsk", baud_rate=(1100, 1300), deviation_hz=(400, 800)),
)
```

Call the loaded registry with the analyzer result.

```python
names = decoder_registry.matching_decoders(
    result.candidate,
    bandwidth_hz=result.bandwidth_hz,
    baud_rate=result.baud_rate,
    deviation_hz=result.deviation_hz,
)
```

Each profile requires an exact mode and all of its specified inclusive
ranges. Missing measurements fail a required range. Any matching profile
includes that decoder once. The returned names are alphabetical and imply
no ranking or protocol identification. A decoder without profiles stays
available for manual selection. These declarations do not start a decoder,
change the frontend catalog or apply receiver settings.

For example, GMSK can appear alongside FSK when the binary modulation index
(2 × deviation / baud) is near 0.5. The provisional range of 0.4 to 0.6
allows for measurement error. Other FSK signals can have that index, and
this test cannot prove Gaussian shaping. A specific GFSK profile needs
the shaped-transition hint.

## Integration plan

Both live and playback sources should pass contiguous snapshots to
`vfos.signalanalysis.analyze_signal`. Discard snapshots across retunes, rate
changes or missing samples. The local file tool is for offline testing only.
Keep file access out of the live request path.

The manual VFO should show a summary and optional technical details, support
reanalysis and validate suggestions against the decoder catalog. Apply should
be the only action that changes settings. Leave uncertain parameters alone.

Further targets include multilevel ASK, faster OOK, additional chirp modes,
NOAA APT and SSTV. Test protocol recognition
separately from modulation. Validate on independently labelled live captures
and recordings before recommending settings. Track incorrect suggestions,
abstentions and false alarms separately for each signal type and SNR range.

## Indoor RTL-SDR trial, 2026-12-30

Short receive-only snapshots used an R820T with a telescoping antenna by a
window at 1.024 MS/s. The analyzer operated offline on IQ in memory. The
driver reported a PLL warning at initialization. The initial survey showed
overload, so gain was reduced before evaluating the broadcast stations.
No ADC rail hits appeared in the scored FM samples.

| Check | Observation |
| --- | --- |
| Broadcast FM, 220 kHz span, 3.7 dB gain | WFM on all seven channels with a distinct 19 kHz stereo pilot. No signal on the additional comparison channel. |
| 162.400 MHz, 20 kHz span, 22.9 dB gain | NFM on seven of ten 0.512 s snapshots in two runs. Three abstentions. An earlier 1.024 s sample at 32.8 dB also gave NFM. |
| 162.100 and 162.000 MHz | After guarding against sparse peaks below 0 dB integrated SNR, the five repeat samples per channel gave no signal and uncertain respectively. Neither generated a mode suggestion. |
| Broadcast RDS | An independent decoder recovered station IDs on all three broadcasts. The analyzer measured energy around 57 kHz in their demodulated multiplexes but gave no modulation or symbol rate. |

Separately, in software only, fifteen generated FSK, BPSK and QPSK signals
were added to real background IQ. All fifteen gave the expected family and
a rate within 1 baud of the generated clock after rounding. FSK deviation
was within 1% of the generated half-spacing. These controlled examples
do not validate over-the-air digital identification. The repeated weather
samples also represent only one transmitter. No raw recordings were kept.
