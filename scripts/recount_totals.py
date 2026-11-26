#!/usr/bin/env python
"""Recompute size fields of existing round-trip records in results/lm_baseline.jsonl with
the current accounting (scripts/run_baseline.py): total = coded text + model (parameters x
16 bits, not zipped) + zipped code, config and tokenizer. Needs the models locally. Old
fields are kept under "superseded"; the file is rewritten in place.

    python scripts/recount_totals.py
"""

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_baseline import RESULTS, decompressor_size, size_report  # noqa: E402

OLD = ("decompressor", "total_bytes", "bpb", "ttft_weights_bytes", "coded_text_bytes")


def main() -> int:
    out, n = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for line in RESULTS.read_text().splitlines():
            r = json.loads(line)
            if "round_trip_ok" in r and "decompressor" in r and "superseded" not in r:
                weights = r.get("ttft_weights_bytes", 0)
                dsize = decompressor_size(r["model"], Path(tmp))
                r["superseded"] = {k: r.pop(k) for k in OLD if k in r}
                r["decompressor"] = dsize
                r.update(size_report(r["compressed_bytes"], weights, dsize))
                r["bpb"] = round(8 * r["coded_text_bytes"] / r["original_bytes"], 5)
                n += 1
                print(f"{r['model']:45s} {r.get('note', '')[:30]:30s} coded {r['coded_text_bytes']:>11,} "
                      f"model {dsize['model_bytes']:>13,} ({dsize['model_params']:,} params) "
                      f"code {dsize['code_zipped_bytes']:>11,} total {r['total_bytes']:>13,}")
            out.append(json.dumps(r))
    RESULTS.write_text("\n".join(out) + "\n")
    print(f"recounted {n} records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
