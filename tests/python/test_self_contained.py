"""R4: decompression reads only the compressed file and the decompressor; no data files, no network.

The CLI runs under a Python audit hook that records every file open and network call.
"""

import json
import subprocess
import sys

import pytest

from conftest import ROOT, TEXT_CASES

AUDIT = r"""
import json, sys
opened, network = [], []
def hook(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        opened.append(args[0] if isinstance(args[0], str) else args[0].decode(errors="replace"))
    elif event.startswith("socket."):
        network.append(event)
sys.addaudithook(hook)
from lmc.cli import main
report, argv = sys.argv[1], sys.argv[2:]
rc = main(argv)
result = {"rc": rc, "opened": list(opened), "network": list(network)}
with open(report, "w") as f:
    json.dump(result, f)
"""


def _audited(tmp_path, *argv) -> dict:
    report = tmp_path / "audit.json"
    r = subprocess.run([sys.executable, "-c", AUDIT, str(report), *map(str, argv)], cwd=ROOT,
                       capture_output=True, timeout=600)
    assert report.exists(), r.stderr.decode()
    return json.loads(report.read_text())


def _check(result: dict, allow_model_files: bool) -> None:
    assert result["rc"] == 0
    assert result["network"] == [], "decompression must not use the network"
    data_dir = str(ROOT / "data")
    assert not [p for p in result["opened"] if p.startswith(data_dir)], "must not read enwik8/enwik9 or other data"
    if not allow_model_files:
        assert not [p for p in result["opened"] if "huggingface" in p], "must not read any model files"


def test_order0_decompression_is_self_contained(cli, tmp_path):
    src, comp = tmp_path / "in.txt", tmp_path / "in.lmc"
    src.write_bytes(TEXT_CASES["wiki markup"])
    assert cli("compress", "--model", "order0", src, comp).returncode == 0
    result = _audited(tmp_path, "decompress", comp, tmp_path / "out.txt")
    _check(result, allow_model_files=False)
    assert (tmp_path / "out.txt").read_bytes() == src.read_bytes()


@pytest.mark.lm
def test_lm_decompression_reads_no_data_and_no_network(cli, tmp_path, lm_model):
    """The Python prototype loads the model from the local Hugging Face cache, which stands in
    for weights embedded in the deployed decompressor. It must not touch data/ or the network."""
    src, comp = tmp_path / "in.txt", tmp_path / "in.lmc"
    src.write_bytes(TEXT_CASES["ascii"][:300])
    r = cli("compress", "--model", lm_model, "--device", "cpu", "--ctx", "32", src, comp, timeout=600)
    assert r.returncode == 0, r.stderr.decode()
    result = _audited(tmp_path, "decompress", comp, tmp_path / "out.txt")
    _check(result, allow_model_files=True)
    assert (tmp_path / "out.txt").read_bytes() == src.read_bytes()
