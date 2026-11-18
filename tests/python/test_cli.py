"""Interface: CLI round trips, exit codes and stderr messages (spec Interface, R1, R5, R7)."""

import pytest

from conftest import TEXT_CASES


@pytest.mark.parametrize("name", ["empty", "one byte", "4-byte utf8", "NFD combining", "CRLF and tabs"])
def test_cli_roundtrip(cli, tmp_path, name):
    src, comp, out = tmp_path / "in.txt", tmp_path / "in.lmc", tmp_path / "out.txt"
    src.write_bytes(TEXT_CASES[name])
    r = cli("compress", "--model", "order0", "--streams", "2", src, comp)
    assert r.returncode == 0, r.stderr.decode()
    r = cli("decompress", comp, out)
    assert r.returncode == 0, r.stderr.decode()
    assert out.read_bytes() == src.read_bytes()


def test_cli_is_deterministic_across_processes(cli, tmp_path):
    src = tmp_path / "in.txt"
    src.write_bytes(TEXT_CASES["wiki markup"])
    for name in ("a.lmc", "b.lmc"):
        assert cli("compress", "--model", "order0", src, tmp_path / name).returncode == 0
    assert (tmp_path / "a.lmc").read_bytes() == (tmp_path / "b.lmc").read_bytes()


def test_cli_progress_reports_size(cli, tmp_path):
    src = tmp_path / "in.txt"
    src.write_bytes(TEXT_CASES["ascii"])
    r = cli("compress", "--model", "order0", "--progress", src, tmp_path / "o.lmc")
    assert r.returncode == 0 and b"bpb" in r.stderr


def _assert_error(r, fragment: str):
    assert r.returncode != 0
    assert r.stderr.startswith(b"lmc: error:") or r.returncode == 2
    assert fragment.encode() in r.stderr, r.stderr.decode()
    assert b"Traceback" not in r.stderr


def test_cli_decompress_garbage(cli, tmp_path):
    bad = tmp_path / "bad.lmc"
    bad.write_bytes(b"definitely not compressed" * 10)
    _assert_error(cli("decompress", bad, tmp_path / "out"), "not a compressed file")
    assert not (tmp_path / "out").exists(), "no output file on failure"


def test_cli_decompress_truncated(cli, tmp_path):
    src, comp = tmp_path / "in.txt", tmp_path / "in.lmc"
    src.write_bytes(TEXT_CASES["ascii"])
    assert cli("compress", "--model", "order0", src, comp).returncode == 0
    comp.write_bytes(comp.read_bytes()[:-10])
    _assert_error(cli("decompress", comp, tmp_path / "out"), "truncated")


def test_cli_missing_input(cli, tmp_path):
    _assert_error(cli("compress", "--model", "order0", tmp_path / "nope", tmp_path / "o"), "No such file")


def test_cli_same_input_and_output(cli, tmp_path):
    src = tmp_path / "in.txt"
    src.write_bytes(b"hello")
    _assert_error(cli("compress", "--model", "order0", src, src), "different files")
    assert src.read_bytes() == b"hello"


def test_cli_sfx_not_implemented_yet(cli, tmp_path):
    src = tmp_path / "in.txt"
    src.write_bytes(b"hello")
    _assert_error(cli("compress", "--sfx", "--model", "order0", src, tmp_path / "a"), "not implemented")


@pytest.mark.parametrize("args,fragment", [
    (["--ctx", "2"], "--ctx"),
    (["--streams", "-1"], "--streams"),
    (["--threads", "0"], "--threads"),
])
def test_cli_rejects_bad_options(cli, tmp_path, args, fragment):
    src = tmp_path / "in.txt"
    src.write_bytes(b"hello")
    _assert_error(cli("compress", "--model", "order0", *args, src, tmp_path / "o"), fragment)


def test_cli_usage_error_exit_code(cli):
    r = cli("compress")
    assert r.returncode == 2 and b"usage" in r.stderr
