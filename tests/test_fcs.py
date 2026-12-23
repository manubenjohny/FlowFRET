import numpy as np
import pytest

from flowfret.core.fcs import FCSError, map_channels, open_fcs
from flowfret.core.settings import ChannelSettings, Settings
from flowfret.core.store import load_fcs, prune_cache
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
