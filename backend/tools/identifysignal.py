"""Offline experiment. Run from backend with python -m tools.identifysignal --help."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from vfos.signalanalysis import MAX_SAMPLES, analyze_signal
from workers.sigmfplaybackworker import get_bytes_per_sample, parse_iq_samples, read_whole_samples


def analyze_recording(meta_path: Path, frequency_hz: float, span_hz: float, start: int = 0):
    """Read at most one snapshot from a local SigMF pair without crossing a retune or gap."""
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
    stop = start + MAX_SAMPLES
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

    with meta_path.with_suffix(".sigmf-data").open("rb") as stream:
        stream.seek(start * stride)
        data = read_whole_samples(stream, stop - start, stride)
    return analyze_signal(parse_iq_samples(data, datatype), rate, frequency_hz - centre, span_hz)


def main():
    parser = argparse.ArgumentParser(description="Measure one VFO in a local SigMF recording")
    parser.add_argument("metadata", type=Path)
    parser.add_argument("--frequency", required=True, type=float, help="VFO frequency in Hz")
    parser.add_argument("--span", required=True, type=float, help="Full search width in Hz")
    parser.add_argument("--start", type=int, default=0, help="First sample index")
    args = parser.parse_args()
    try:
        result = analyze_recording(args.metadata, args.frequency, args.span, args.start)
    except (OSError, KeyError, ValueError, IndexError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(asdict(result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
