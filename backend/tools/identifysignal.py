"""Offline experiment. Run from backend with python -m tools.identifysignal --help."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from vfos.signalanalysis import MAX_SAMPLES, analyze_sequence
from workers.sigmfplaybackworker import get_bytes_per_sample, parse_iq_samples, read_whole_samples


def analyze_recording(
    meta_path: Path,
    frequency_hz: float,
    span_hz: float,
    start: int = 0,
    *,
    vfo_is_carrier: bool = False,
    snapshots: int = 1,
):
    """Stream bounded snapshots from a local SigMF pair up to a retune or gap."""
    if not 1 <= snapshots <= 5:
        raise ValueError("Expected one to five snapshots")
    if start < 0 or meta_path.suffix != ".sigmf-meta":
        raise ValueError("Expected a SigMF metadata file and non-negative start sample")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    info = metadata["global"]
    rate = float(info["core:sample_rate"])
    datatype = info["core:datatype"]
    stride = get_bytes_per_sample(datatype)
    if not stride or info.get("core:offset") or info.get("core:num_channels", 1) != 1:
        raise ValueError("Expected a supported, single-channel recording starting at sample zero")

    centre = None
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid recording sample rate")
    # Read longer narrow-channel captures at high input rates. Bound both
    # memory and disk reads, even for unreasonable rates in metadata.
    factor = min(8, max(1, int(rate / 1_000_000))) if span_hz <= 100_000 else 1
    block_size = MAX_SAMPLES * factor
    stop = start + block_size * snapshots
    for capture in sorted(metadata["captures"], key=lambda c: int(c.get("core:sample_start") or 0)):
        if capture.get("core:header_bytes"):
            raise ValueError("Capture headers are not supported")
        index = int(capture.get("core:sample_start") or 0)
        if index > start:
            stop = min(stop, index)
            break
        if "core:frequency" in capture:
            centre = float(capture["core:frequency"])
    if centre is None:
        raise ValueError("No capture frequency at the requested start")
    for note in metadata.get("annotations", []):
        if note.get("core:label") == "gap":
            index = int(note["core:sample_start"])
            if start < index < stop:
                stop = index

    offset = frequency_hz - centre
    if not math.isfinite(offset) or abs(offset) + span_hz > rate / 2:
        raise ValueError("Channel and noise reference must fit in the sampled spectrum")
    # Keep the selected carrier away from the analyzer's DC removal bin.
    output_offset = offset if factor == 1 else rate / factor / 4

    def blocks(stream):
        stream.seek(start * stride)
        for index in range(start, stop, block_size):
            data = read_whole_samples(stream, min(block_size, stop - index), stride)
            # A partial tail can have insufficient FFT resolution for a
            # channel that was valid in the first block.
            if index > start and len(data) < block_size * stride:
                break
            samples = parse_iq_samples(data, datatype)
            if factor > 1 and len(samples):
                # Remove receiver DC before translation. Mix in chunks to
                # avoid allocating a full-rate double-precision oscillator.
                samples = samples - samples.mean()
                step = 2j * np.pi * (output_offset - offset) / rate
                for pos in range(0, len(samples), 65536):
                    chunk = samples[pos : pos + 65536]
                    chunk *= np.exp(step * np.arange(pos, pos + len(chunk)))
                samples = resample_poly(samples, 1, factor)
            yield samples
            if len(data) < block_size * stride:
                break

    with meta_path.with_suffix(".sigmf-data").open("rb") as stream:
        return analyze_sequence(
            blocks(stream), rate / factor, output_offset, span_hz, vfo_is_carrier=vfo_is_carrier
        )


def main():
    parser = argparse.ArgumentParser(description="Measure one VFO in a local SigMF recording")
    parser.add_argument("metadata", type=Path)
    parser.add_argument("--frequency", required=True, type=float, help="VFO frequency in Hz")
    parser.add_argument("--span", required=True, type=float, help="Full search width in Hz")
    parser.add_argument("--start", type=int, default=0, help="First sample index")
    parser.add_argument(
        "--snapshots",
        type=int,
        choices=range(1, 6),
        default=1,
        help="Maximum consecutive snapshots to check for narrow FM after a pause",
    )
    parser.add_argument(
        "--vfo-is-carrier",
        action="store_true",
        help="Treat the selected frequency as a known suppressed carrier for sideband hints",
    )
    args = parser.parse_args()
    try:
        result = analyze_recording(
            args.metadata,
            args.frequency,
            args.span,
            args.start,
            vfo_is_carrier=args.vfo_is_carrier,
            snapshots=args.snapshots,
        )
    except (OSError, KeyError, ValueError, IndexError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(asdict(result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
