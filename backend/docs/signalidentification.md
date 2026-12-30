# Manual VFO signal identification experiment

The offline tool measures one selected channel in a local SigMF pair. Run it
from the backend directory with the project virtual environment.

```sh
./venv/bin/python -m tools.identifysignal recording.sigmf-meta \
    --frequency 1537526000 --span 12000 --start 0
```

Use the absolute VFO frequency and full search width in Hz. Start is a sample
index. Choose a span that contains one complete signal and leaves another half
span of clear spectrum on each side for estimating noise. The tool reads at
most 1,048,576 complex samples, stopping before a capture change or Ground
Station gap marker. It needs at least 32,768 samples and 64 FFT bins across
the search width. Use a narrower sample rate for very narrow channels.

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
- A detected signal can have a null candidate. The prototype requires at least 12 dB
  estimated SNR for a hint. It can
  suggest AM, narrowband FM (nfm), wideband FM (wfm), BPSK, QPSK, the FSK
  family, a narrow carrier, slow on/off keying or Morse-like CW. A carrier alone
  cannot establish CW keying. No confidence percentages are calibrated.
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

- For FSK, BPSK and QPSK, `baud_rate` estimates symbols per second from the
  periodic timing of transitions. QPSK carries two bits per symbol. A repeating
  pattern can make a harmonic look like the clock. Short or unchanging data
  may provide no usable timing line.
- For binary FSK, `deviation_hz` is half the measured spacing of the two
  frequency states. Pulse shaping can reduce the apparent spacing. The FSK
  family hint does not distinguish GFSK or GMSK.
- For FM, `deviation_hz` is half the range between the 0.5th and 99.5th
  percentiles of instantaneous frequency. This describes the sampled audio.
  Quiet programme material can make a wideband station appear narrow.
  The analyzer leaves intermediate widths unclassified. Stereo capability
  and maximum transmitter deviation require separate evidence.

For an initial live check, record a strong local FM station away from the
receiver centre, then an empty comparison channel at the same gain. Start
with a 220000 Hz search width for wideband FM or 24000 Hz for narrowband FM.
Use a single isolated channel with enough room on both sides for noise.

## Extending recognition and decoder matching

The signal analyzer owns the measurements and recognition rules. It can
identify modes even with no compatible decoder installed. A new waveform
requires a detector with positive and negative IQ tests. For example,
`vfos/keying.py` looks at the full snapshot for distinct on/off states.
Repeated pulses suggest OOK. CW additionally requires short and long marks,
intra-character gaps and longer gaps consistent with Morse timing. This
cannot establish message content. Other pulse trains can mimic that timing,
and short captures may miss it. There is no Morse demodulator or text decoder
in this change.

For windowed recognition, `agreeing_windows` counts supporting windows out of
three. A narrow FM hint can survive one pause if two windows agree and the
third contains a coherent carrier close to the same centre. This result omits
deviation. Other windowed hints require all three votes. A count is not a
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
this test cannot prove Gaussian shaping. A specific GFSK profile waits
for independent waveform evidence.

## Integration plan

Both live and playback sources should pass contiguous snapshots to
`vfos.signalanalysis.analyze_signal`. Discard snapshots across retunes, rate
changes or missing samples. The local file tool is for offline testing only.
Keep file access out of the live request path.

The manual VFO should show a summary and optional technical details, support
reanalysis and validate suggestions against the decoder catalog. Apply should
be the only action that changes settings. Leave uncertain parameters alone.

Further targets include USB and LSB, multilevel ASK, faster OOK, GFSK and
GMSK, LoRa, AFSK, NOAA APT and SSTV. Test protocol recognition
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
