import os
import subprocess
import sys
from pathlib import Path

import pytest

# No network in tests (R4); models must already be cached.
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ENWIK8 = ROOT / "data" / "canonical" / "enwik8"
LM_CANDIDATES = ("HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-0.6B")

# UTF-8 inputs that exercise R2/R3 edge cases.
TEXT_CASES = {
    "empty": b"",
    "one byte": b"a",
    "newline only": b"\n",
    "ascii": b"The quick brown fox jumps over the lazy dog.\n" * 20,
    "2-byte utf8": "naïve café façade über straße\n".encode() * 10,
    "3-byte utf8": "日本語のテキスト。中文文本。\n".encode() * 10,
    "4-byte utf8": "emoji 🎉👨‍👩‍👧 𝄞 math 𝔸\n".encode() * 10,
    "NFD combining": "cafe\u0301 A\u030angstro\u0308m\n".encode() * 10,
    "CRLF and tabs": b"line one\r\n\tline two\r\n  trailing  \r\n" * 10,
    "special-token text": b"<|endoftext|><|im_start|>user\nhi<|im_end|><think>x</think>\n" * 10,
    "wiki markup": b"[[Link|text]] {{Infobox|a=1}} <ref>x</ref> &amp; '''bold'''\n" * 10,
    "long run": b"a" * 20000,
}


def run_lmc(*args, timeout: float = 120, cwd: Path = ROOT) -> subprocess.CompletedProcess:
    """Run the CLI in a fresh process, as a user would."""
    return subprocess.run([sys.executable, "-m", "lmc", *map(str, args)], cwd=cwd,
                          capture_output=True, timeout=timeout, env=dict(os.environ))


@pytest.fixture
def cli():
    return run_lmc


@pytest.fixture(scope="session")
def enwik8_sample() -> bytes:
    if not ENWIK8.is_file():
        pytest.skip("data/canonical/enwik8 not present (run scripts/fetch_data.sh)")
    from lmc.datasets import verify_dataset

    data = ENWIK8.read_bytes()
    verify_dataset("enwik8", data)  # C1.1: verify before use
    return data[:200_000]


@pytest.fixture(scope="session")
def lm_model() -> str:
    """The first locally cached causal LM from LM_CANDIDATES (smallest first)."""
    from huggingface_hub import snapshot_download

    for name in LM_CANDIDATES:
        try:
            snapshot_download(name, local_files_only=True)
            return name
        except Exception:
            continue
    pytest.skip(f"none of {LM_CANDIDATES} is cached locally")
