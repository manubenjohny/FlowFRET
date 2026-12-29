import numpy as np
import pytest

from flowfret.core.fcs import FCSError, map_channels, open_fcs
from flowfret.core.settings import ChannelSettings, Settings
from flowfret.core.store import detector_top, load_fcs, prune_cache
from synth import NAMES, write_fcs


@pytest.fixture
def values():
    return np.random.default_rng(1).integers(0, 60000, (5000, len(NAMES))).astype(float)


@pytest.mark.parametrize("version", ["FCS2.0", "FCS3.0", "FCS3.1", "FCS3.2"])
@pytest.mark.parametrize("endian", ["<", ">"])
@pytest.mark.parametrize(("datatype", "bits"), [("F", 32), ("D", 64), ("I", 16), ("I", 32)])
def test_formats(tmp_path, values, version, endian, datatype, bits):
    f = open_fcs(write_fcs(tmp_path / "a.fcs", NAMES, values, version, datatype, endian, bits))
    assert f.n_events == 5000 and not f.warnings
    np.testing.assert_array_equal(f.read([0, 5, 6]), values[:, [0, 5, 6]].T)


def test_data_far_into_the_file(tmp_path, values):
    # The MATLAB reader kept only the last four digits of the offset
    f = open_fcs(write_fcs(tmp_path / "a.fcs", NAMES, values, data_start=123_456))
    np.testing.assert_array_equal(f.read([4]), values[:, [4]].T)


def test_offsets_too_large_for_the_header(tmp_path, values):
    f = open_fcs(write_fcs(tmp_path / "a.fcs", NAMES, values, big_offsets=True))
    np.testing.assert_array_equal(f.read([4]), values[:, [4]].T)


def test_integer_range_masks_unused_bits(tmp_path):
    data = np.array([[1023.0, 5.0], [1024 + 7, 2048 + 9]])
    path = write_fcs(tmp_path / "a.fcs", ["A", "B"], data, "FCS2.0", "I", extra={"$P1R": 1024, "$P2R": 1024})
    np.testing.assert_array_equal(open_fcs(path).read([0, 1]), [[1023, 7], [5, 9]])


def test_escaped_delimiter_and_log_warning(tmp_path, values):
    path = write_fcs(tmp_path / "a.fcs", NAMES, values, datatype="I", extra={"$FIL": "a/b", "$P1E": "4.0,1"})
    f = open_fcs(path)
    assert f.text["$FIL"] == "a/b" and "FSC-A" in f.warnings[0]


def test_truncated_file(tmp_path, values):
    path = write_fcs(tmp_path / "a.fcs", NAMES, values)
    raw = path.read_bytes()
    path.write_bytes(raw[: len(raw) - 1000 * 32 - 3])
    f = open_fcs(path)
    assert f.n_events == 3999 and "truncated" in f.warnings[0]
    np.testing.assert_array_equal(f.read([1]), values[:3999, [1]].T)


@pytest.mark.parametrize("content", [b"", b"FCS3.0", b"hello world" * 20, b"FCS3.0    " + b" " * 60])
def test_not_an_fcs_file(tmp_path, content):
    path = tmp_path / "bad.fcs"
    path.write_bytes(content)
    with pytest.raises(FCSError):
        open_fcs(path)


def test_channel_mapping(tmp_path, values):
    f = open_fcs(write_fcs(tmp_path / "a.fcs", NAMES, values))
    s = ChannelSettings()
    roles = {r: NAMES[i] for r, i in map_channels(f.channels, s.tokens, s.explicit).items()}
    assert roles == {"FSCA": "FSC-A", "FSCH": "FSC-H", "SSCA": "SSC-A", "SSCH": "SSC-H",
                     "CFP": "BV421-A", "YFP": "FITC-A", "FRET": "BV510-A"}  # fmt: skip
    assert map_channels(f.channels, s.tokens, {"CFP": "Time"})["CFP"] == 7


def test_missing_channel_names_the_problem(tmp_path, values):
    path = write_fcs(tmp_path / "a.fcs", ["A", "B"], values[:, :2])
    with pytest.raises(FCSError, match="CFP, YFP, FRET.*A, B"):
        load_fcs(path, Settings())


def test_disk_cache_gives_the_same_events(tmp_path, values):
    path = write_fcs(tmp_path / "a.fcs", NAMES, values)
    s = Settings()
    plain, _ = load_fcs(path, s)
    s.storage.cache_above_mb = 0.0
    for _ in range(2):  # written, then reused
        cached, _ = load_fcs(path, s)
        assert isinstance(cached["CFP"].base, np.memmap) or isinstance(cached["CFP"], np.memmap)
        for r in plain.columns:
            np.testing.assert_array_equal(cached[r], plain[r])
    assert len(list((tmp_path / "cache").glob("*.npy"))) == 1
    write_fcs(path, NAMES, values[::-1])  # a changed file must not come from the cache
    again, _ = load_fcs(path, s)
    np.testing.assert_array_equal(again["CFP"], values[::-1, 5])
    del cached, again
    assert prune_cache(0) > 0


SCATTER = ["FSC-A", "FSC-H", "SSC-A", "SSC-H"]


@pytest.mark.parametrize("names, extra, want", [
    # Height before area, as some programs write them
    (["FITC-H", "FITC-A", "BV421-H", "BV421-A", "BV510-H", "BV510-A"], {}, ("BV421-A", "FITC-A", "BV510-A")),
    (["405-450/50-A", "405-530/30-A", "488-530/30-A"], {}, ("405-450/50-A", "488-530/30-A", "405-530/30-A")),
    (["V450/50-A", "V525/50-A", "B525/40-A"], {}, ("V450/50-A", "B525/40-A", "V525/50-A")),
    # Only the keywords for laser and filter tell
    (["Ch1-A", "Ch2-A", "Ch3-A"], {"$P5L": 405, "$P5F": "450/45", "$P6L": 405, "$P6F": "525/40", "$P7L": 488,
                                   "$P7F": "525/40"}, ("Ch1-A", "Ch3-A", "Ch2-A")),
    (["my CFP", "my YFP", "CFP-YFP FRET"], {}, ("my CFP", "my YFP", "CFP-YFP FRET")),
    (["PB450-A", "KO525-A", "FITC-A"], {}, ("PB450-A", "FITC-A", "KO525-A")),
    (["Ch1-A", "Ch2-A", "Ch3-A"], {}, (None, None, None)),
])  # fmt: skip
def test_channels_of_other_cytometers(tmp_path, names, extra, want):
    names = [*SCATTER, *names]
    f = open_fcs(write_fcs(tmp_path / "a.fcs", names, np.ones((50, len(names))), extra=extra))
    s = ChannelSettings()
    found = {r: f.channels[i].name for r, i in map_channels(f.channels, s.tokens, s.explicit).items()}
    assert tuple(found.get(r) for r in ("CFP", "YFP", "FRET")) == want
    assert [found[r] for r in ("FSCA", "FSCH", "SSCA", "SSCH")] == SCATTER


def test_scatter_with_other_names(tmp_path):
    names = ["FS 488/10-H", "FS 488/10-A", "SS 488/10-H", "SS 488/10-A"]
    f = open_fcs(write_fcs(tmp_path / "a.fcs", names, np.ones((5, 4))))
    s = ChannelSettings()
    assert map_channels(f.channels, s.tokens, {}) == {"FSCA": 1, "FSCH": 0, "SSCA": 3, "SSCH": 2}


def test_choice_for_a_cytometer_wins(tmp_path, values):
    path = write_fcs(tmp_path / "a.fcs", NAMES, values, extra={"$CYT": "Mine"})
    s = Settings()
    s.channels.explicit = {"CFP": "BV421-A"}
    s.channels.by_cytometer["Mine"] = {"CFP": "BV510-A", "YFP": "FITC-A", "FRET": "BV421-A", "SSCA": ""}
    names = load_fcs(path, s)[0].names
    assert (names["CFP"], names["FRET"], "SSCA" in names) == ("BV510-A", "BV421-A", False)
    s.channels.by_cytometer["Mine"]["CFP"] = "Gone-A"  # another set of detectors: the usual rules
    assert load_fcs(path, s)[0].names["CFP"] == "BV421-A"
    assert Settings.from_dict(s.to_dict()) == s


def test_top_of_a_detector():
    rng = np.random.default_rng(1)
    v = rng.lognormal(8, 1, 50_000).astype("f4")
    assert detector_top(v, 262144) == ("range", 262144) and detector_top(v, 2**24) == ("range", 2**24)
    assert detector_top(v, 1024)[0] == detector_top(v, 0)[0] == "seen"  # a range that cannot be true
    assert detector_top(np.minimum(v, 20000), 2**32) == ("range", 20000)  # saturated below the stated end
    assert detector_top(np.minimum(v, 262143), 262144) == ("range", 262144)
    blank = rng.poisson(5, 50_000).astype("f4")
    assert detector_top(blank, 1024) == ("range", 1024) and detector_top(blank[:0], 1024) == ("range", 1024)
