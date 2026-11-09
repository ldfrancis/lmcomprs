#!/usr/bin/env bash
# Download, extract and verify (size, MD5, SHA-1) enwik8 and enwik9 (DATA_CONTRACT.md, C1).
# Usage: scripts/fetch_data.sh [enwik8] [enwik9]   (default: both)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
CANON="$ROOT/data/canonical"
mkdir -p "$RAW" "$CANON"

expected_size() { case "$1" in enwik8) echo 100000000 ;; enwik9) echo 1000000000 ;; esac; }
expected_md5()  { case "$1" in enwik8) echo a1fa5ffddb56f4953e226637dabbb36a ;; enwik9) echo e206c3450ac99950df65bf70ef61a12d ;; esac; }
expected_sha1() { case "$1" in enwik8) echo 57b8363b814821dc9d47aa4d41f58733519076b2 ;; enwik9) echo 2996e86fb978f93cca8f566cc56998923e7fe581 ;; esac; }

md5_of() {
  if command -v md5sum >/dev/null; then md5sum "$1" | cut -d' ' -f1
  else md5 -q "$1"; fi
}

sha1_of() {
  if command -v sha1sum >/dev/null; then sha1sum "$1" | cut -d' ' -f1
  else shasum -a 1 "$1" | cut -d' ' -f1; fi
}

fetch() {
  local name="$1" zip="$RAW/$1.zip" out="$CANON/$1"

  if [[ ! -f "$zip" ]]; then
    echo "[$name] downloading"
    curl -fL --retry 3 -o "$zip.part" "http://mattmahoney.net/dc/$name.zip"
    mv "$zip.part" "$zip"
  else
    echo "[$name] $zip already present, skipping download"
  fi

  if [[ ! -f "$out" ]]; then
    echo "[$name] extracting"
    unzip -p "$zip" "$name" > "$out.part"
    mv "$out.part" "$out"
  fi

  local size md5 sha1
  size=$(stat -f%z "$out" 2>/dev/null || stat -c%s "$out")
  md5=$(md5_of "$out")
  sha1=$(sha1_of "$out")
  if [[ "$size" != "$(expected_size "$name")" || "$md5" != "$(expected_md5 "$name")" || "$sha1" != "$(expected_sha1 "$name")" ]]; then
    echo "[$name] VERIFY FAILED: size=$size md5=$md5 sha1=$sha1" >&2
    exit 1
  fi
  chmod a-w "$zip" "$out"
  echo "[$name] OK size=$size md5=$md5 sha1=$sha1 (read-only)"
}

for name in "${@:-enwik8 enwik9}"; do
  for n in $name; do fetch "$n"; done
done
