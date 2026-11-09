"""Dataset verification (C1, C3) and output-location rules (C2)."""

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CANONICAL = DATA / "canonical"
SPLITS = CANONICAL / "enwik9_splits"
OUTPUTS = DATA / "outputs" / "compression"

KNOWN = {
    "enwik8": (100_000_000, "a1fa5ffddb56f4953e226637dabbb36a", "57b8363b814821dc9d47aa4d41f58733519076b2"),
    "enwik9": (1_000_000_000, "e206c3450ac99950df65bf70ef61a12d", "2996e86fb978f93cca8f566cc56998923e7fe581"),
}
_SPLIT_NAME = re.compile(r"enwik9_[0-9]")


class DatasetError(Exception):
    pass


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p.parent.resolve() / p.name


def dataset_name(path: str | Path) -> str | None:
    """'enwik8', 'enwik9' or 'enwik9_<k>' if `path` is a canonical dataset file, else None."""
    p = _resolve(path)
    if p.parent == CANONICAL and p.name in KNOWN:
        return p.name
    if p.parent == SPLITS and _SPLIT_NAME.fullmatch(p.name):
        return p.name
    return None


def _expected(name: str) -> tuple[int, str, str]:
    if name in KNOWN:
        return KNOWN[name]
    sums = {}
    for fname in ("MD5SUMS", "SHA1SUMS"):
        try:
            for line in (SPLITS / fname).read_text().splitlines():
                digest, _, file = line.strip().partition("  ")
                if file.strip().lstrip("*") == name:
                    sums[fname] = digest.lower()
        except OSError as e:
            raise DatasetError(f"cannot read {fname} for {name}: {e}") from None
    if len(sums) != 2:
        raise DatasetError(f"{name} is not listed in MD5SUMS/SHA1SUMS")
    return 100_000_000, sums["MD5SUMS"], sums["SHA1SUMS"]


def verify_dataset(name: str, data: bytes) -> None:
    """Size, MD5 and SHA-1 must all match before a dataset is used (C1.1, C3.2)."""
    size, md5, sha1 = _expected(name)
    if len(data) != size or hashlib.md5(data).hexdigest() != md5 or hashlib.sha1(data).hexdigest() != sha1:
        raise DatasetError(f"{name} failed verification (size, MD5 or SHA-1 mismatch); refusing to use it")


def check_output_path(output: str | Path, dataset: str | None = None) -> None:
    """Inside data/, only data/outputs/compression/ is writable (C2.1); dataset output goes
    under data/outputs/compression/<dataset>/ (C2.2)."""
    p = _resolve(output)
    if p.is_relative_to(DATA) and not p.is_relative_to(OUTPUTS):
        raise DatasetError(f"refusing to write {output}: inside data/, output may only go under "
                           f"{OUTPUTS.relative_to(ROOT)}/")
    if dataset is not None and not p.is_relative_to(OUTPUTS / dataset):
        raise DatasetError(f"output from {dataset} must be written under "
                           f"{(OUTPUTS / dataset).relative_to(ROOT)}/<run-id>/")
