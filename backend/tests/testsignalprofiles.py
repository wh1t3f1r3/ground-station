"""An analyzer hint can match zero, one or several installed decoders."""

import pytest

from demodulators.decoderspec import DecoderCapabilities, SignalProfile
from pipeline.registries.decoderregistry import decoder_registry


def _decoder(name, *profiles):
    return DecoderCapabilities(
        name, object, True, None, None, 20000, False, [], "Test decoder", signal_profiles=profiles
    )


def test_optional_profiles_do_not_change_the_frontend_catalog(monkeypatch):
    original = _decoder("example")
    capable = _decoder("example", SignalProfile("custom"))
    assert original.describe() == capable.describe()
    monkeypatch.setattr(decoder_registry, "_decoders", {"example": capable, "old": original})
    assert decoder_registry.matching_decoders("custom") == ["example"]
    assert decoder_registry.matching_decoders("cw") == []
    assert decoder_registry.matching_decoders(None) == []


def test_matching_requires_all_declared_measurements(monkeypatch):
    profile = SignalProfile(
        "fsk",
        bandwidth_hz=(6000, 12000),
        baud_rate=(1200, 9600),
        deviation_hz=(500, 5000),
        modulation_index=(0.4, 0.6),
    )
    decoders = {
        "specific": _decoder("specific", profile, SignalProfile("gmsk")),
        "generic": _decoder("generic", SignalProfile("fsk")),
    }
    monkeypatch.setattr(decoder_registry, "_decoders", decoders)
    match = decoder_registry.matching_decoders
    assert match("gmsk") == ["specific"]
    assert match("fsk") == ["generic"]
    common = dict(bandwidth_hz=12000, baud_rate=9600, deviation_hz=2400)
    assert match("fsk", **common) == ["generic", "specific"]
    for key, value in (
        ("bandwidth_hz", 13000),
        ("baud_rate", None),
        ("deviation_hz", 4800),
        ("deviation_hz", None),
        ("baud_rate", 0),
    ):
        assert match("fsk", **{**common, key: value}) == ["generic"]


@pytest.mark.parametrize("bad", [(100, 20), (0, float("inf")), (True, 12), (-1, 2), (1,), "abc"])
def test_invalid_declarations_are_rejected(bad):
    with pytest.raises(ValueError):
        SignalProfile("fsk", baud_rate=bad)
    with pytest.raises(ValueError):
        _decoder("broken", bad)


def test_installed_plugins_only_offer_compatible_families():
    loaded = set(decoder_registry.list_decoders())
    for mode in ("bpsk", "gfsk", "gmsk", "fsk", "lora"):
        assert set(decoder_registry.matching_decoders(mode)) == loaded.intersection({mode})
    assert set(decoder_registry.matching_decoders("fsk", baud_rate=9600, deviation_hz=2400)) == (
        loaded.intersection({"fsk", "gmsk"})
    )
