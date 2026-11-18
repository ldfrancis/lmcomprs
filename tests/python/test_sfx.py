"""R8: self-extracting archive. Not implemented yet (tasks T5.x).

These are strict expected failures: once `--sfx` works they start passing, pytest reports
XPASS as a failure, and the markers must be removed so the tests guard the feature.
"""

import hashlib
import os
import subprocess

import pytest

from conftest import TEXT_CASES

NOT_IMPLEMENTED = pytest.mark.xfail(strict=True, reason="--sfx not implemented yet (T5.1-T5.7)")


def _make_archive(cli, tmp_path, data: bytes):
    src, archive = tmp_path / "in.txt", tmp_path / "archive"
    src.write_bytes(data)
    r = cli("compress", "--sfx", "--model", "order0", src, archive)
    assert r.returncode == 0, r.stderr.decode()
    return src, archive


@NOT_IMPLEMENTED
@pytest.mark.parametrize("name", ["empty", "one byte", "wiki markup", "4-byte utf8"])
def test_sfx_restores_original(cli, tmp_path, name):
    src, archive = _make_archive(cli, tmp_path, TEXT_CASES[name])
    assert os.access(archive, os.X_OK), "the archive must be executable"
    out = tmp_path / "out.txt"
    r = subprocess.run([str(archive), str(out)], capture_output=True, timeout=120)
    assert r.returncode == 0
    assert out.read_bytes() == src.read_bytes()


@NOT_IMPLEMENTED
def test_sfx_output_matches_decompress(cli, tmp_path):
    src, archive = _make_archive(cli, tmp_path, TEXT_CASES["wiki markup"])
    assert cli("compress", "--model", "order0", src, tmp_path / "c.lmc").returncode == 0
    assert cli("decompress", tmp_path / "c.lmc", tmp_path / "d.txt").returncode == 0
    subprocess.run([str(archive), str(tmp_path / "s.txt")], check=True, timeout=120)
    assert (tmp_path / "s.txt").read_bytes() == (tmp_path / "d.txt").read_bytes()


@NOT_IMPLEMENTED
def test_sfx_is_deterministic(cli, tmp_path):
    _, a = _make_archive(cli, tmp_path, TEXT_CASES["ascii"])
    first = hashlib.sha256(a.read_bytes()).digest()
    a.unlink()
    _, b = _make_archive(cli, tmp_path, TEXT_CASES["ascii"])
    assert hashlib.sha256(b.read_bytes()).digest() == first


@NOT_IMPLEMENTED
def test_sfx_detects_damaged_payload(cli, tmp_path):
    _, archive = _make_archive(cli, tmp_path, TEXT_CASES["wiki markup"])
    b = bytearray(archive.read_bytes())
    b[-20] ^= 0xFF
    archive.write_bytes(bytes(b))
    r = subprocess.run([str(archive), str(tmp_path / "out")], capture_output=True, timeout=120)
    assert r.returncode != 0 and r.stderr
