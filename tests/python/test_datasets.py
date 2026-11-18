"""R6 and data contracts: C1 (verification), C2 (output location), C3 (splits)."""

import pytest

from conftest import ROOT
from lmc import datasets
from lmc.datasets import DatasetError, check_output_path, dataset_name, verify_dataset

OUT = datasets.OUTPUTS


@pytest.mark.parametrize("path,name", [
    (datasets.CANONICAL / "enwik8", "enwik8"),
    (datasets.CANONICAL / "enwik9", "enwik9"),
    (datasets.SPLITS / "enwik9_3", "enwik9_3"),
    (datasets.CANONICAL / "other.txt", None),
    (ROOT / "README.md", None),
])
def test_dataset_name(path, name):
    assert dataset_name(path) == name


@pytest.mark.parametrize("name", ["enwik8", "enwik9"])
def test_verify_rejects_wrong_data(name):
    with pytest.raises(DatasetError):
        verify_dataset(name, b"not the dataset")


def test_verify_rejects_right_size_wrong_content():
    with pytest.raises(DatasetError):
        verify_dataset("enwik8", bytes(100_000_000))


def test_verify_accepts_real_enwik8(enwik8_sample):
    """The enwik8_sample fixture already verified the full file (C1.1)."""
    assert len(enwik8_sample) > 0


def test_split_without_checksum_files_is_rejected():
    if (datasets.SPLITS / "MD5SUMS").exists():
        pytest.skip("splits exist; this checks the missing-checksums case")
    with pytest.raises(DatasetError):
        verify_dataset("enwik9_0", b"x")


@pytest.mark.parametrize("output", [
    datasets.CANONICAL / "x.lmc",
    datasets.DATA / "raw" / "x.lmc",
    datasets.DATA / "x.lmc",
    datasets.DATA / "outputs" / "x.lmc",
])
def test_writes_inside_data_are_restricted_to_outputs(output):
    with pytest.raises(DatasetError):
        check_output_path(output)


def test_outputs_and_outside_paths_are_allowed(tmp_path):
    check_output_path(OUT / "enwik8" / "run" / "x.lmc")
    check_output_path(tmp_path / "x.lmc")


def test_dataset_output_must_go_under_its_dataset_folder(tmp_path):
    check_output_path(OUT / "enwik8" / "run-1" / "enwik8.lmc", "enwik8")
    for bad in (tmp_path / "e.lmc", OUT / "enwik9" / "run" / "e.lmc", OUT / "e.lmc"):
        with pytest.raises(DatasetError):
            check_output_path(bad, "enwik8")


def test_cli_refuses_dataset_output_outside_outputs(cli, tmp_path):
    """Checked before the dataset is read, so it is fast and needs no data present."""
    r = cli("compress", "--model", "order0", datasets.CANONICAL / "enwik8", tmp_path / "e.lmc")
    assert r.returncode != 0 and b"data/outputs/compression/enwik8" in r.stderr


def test_cli_refuses_writing_into_canonical(cli, tmp_path):
    src = tmp_path / "in.txt"
    src.write_bytes(b"hello")
    r = cli("compress", "--model", "order0", src, datasets.CANONICAL / "should-not-exist.lmc")
    assert r.returncode != 0
    assert not (datasets.CANONICAL / "should-not-exist.lmc").exists()


def test_cli_refuses_restoring_into_raw(cli, tmp_path):
    src, comp = tmp_path / "in.txt", tmp_path / "in.lmc"
    src.write_bytes(b"hello")
    assert cli("compress", "--model", "order0", src, comp).returncode == 0
    r = cli("decompress", comp, datasets.DATA / "raw" / "restored")
    assert r.returncode != 0
    assert not (datasets.DATA / "raw" / "restored").exists()
