# Reproducing the report's figures and tables

This guide maps every figure and table in the project report (`report/`) to the data and
code that produce it. There are two levels:

- **Regenerate from recorded results** (minutes, no GPU): rebuild the figures from the
  result files committed in `results/` and `models/*/`.
- **Re-run the experiments** (hours, needs an NVIDIA H100 for exact reproduction): produce
  the result files themselves.

All commands run from the repository root, inside the virtual environment (see the README's
Setup section).

## 1. Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt -r requirements-train.txt
```

`requirements-train.txt` adds matplotlib (plots) and pyarrow (training data). The report
itself is built with [Tectonic](https://tectonic-typesetting.github.io) (`brew install tectonic`)
or by uploading `report/` to Overleaf.

## 2. Where each figure and table comes from

| Report item | Content | Source data | Code |
|---|---|---|---|
| Figure 1 | Compression and decompression with an LLM | – (illustration) | drawn by hand in draw.io (`report/figures/llm_compression.pdf`) |
| Figure 2 | Knowledge distillation | – (illustration) | drawn by hand in draw.io (`report/figures/knowledge_distillation.pdf`) |
| Table 1 | Datasets | `models/distill-*/run_meta.json` (`corpora` field) | written by `scripts/distill_scratch.py`; numbers copied into the table |
| Table 2 | Teacher and student models | `lmc/distill/shapes.py` (student shapes), Qwen3-0.6B-Base config | – (model definitions) |
| Table 3 | Compression of enwik8 | `results/lm_baseline.jsonl` (one line per verified round trip); `zip` times below | `scripts/run_baseline.py` |
| Figure 3 | Students vs Qwen3-0.6B-Base | `results/lm_baseline.jsonl` (values copied into the script) | `scripts/plot_students.py` |
| Figure 4 | Speed vs number of chunks | `results/streams_sweep.jsonl` | `scripts/bench_streams.py`, `scripts/plot_streams.py` |
| Figure 5 | Qwen compression time by number of chunks | `results/streams_sweep.jsonl`, `results/lm_baseline.jsonl` | `scripts/plot_qwen_streams.py` |
| Fine-tuning sweep (text) | bpb for 1–3 epochs × 4 learning rates | `results/ttft_sweep.jsonl` | `scripts/ttft_sweep.py` |
| Training time and loss curves | per-student logs | `models/distill-*/log.jsonl` | `scripts/distill_scratch.py`, `scripts/plot_sweep.py` |

Sizes are in MB (10^6 bytes). A model's size is its number of parameters × 2 bytes.

## 3. Regenerate the figures from the recorded results (no GPU)

```bash
python scripts/plot_students.py      # -> results/students_vs_base.{png,svg,pdf}      (Figure 3)
python scripts/plot_streams.py       # -> results/streams_speed.{png,svg,pdf}         (Figure 4)
python scripts/plot_qwen_streams.py  # -> results/qwen_streams_speedup.{png,svg,pdf}  (Figure 5)
python scripts/plot_sweep.py results/distill-sweep-1.25Btok.svg models/distill-*-1.25Btok/log.jsonl   # training curves (not in the report)

cp results/students_vs_base.pdf results/streams_speed.pdf results/qwen_streams_speedup.pdf report/figures/
cd report && tectonic main.tex       # -> report/main.pdf
```

To inspect the numbers behind Table 3:

```bash
python - <<'EOF'
import json
for line in open("results/lm_baseline.jsonl"):
    r = json.loads(line)
    if r.get("dataset") == "enwik8" and "round_trip_ok" in r:
        print(r["model"], r.get("note", "")[:40], "text", r["coded_text_bytes"],
              "total", r["total_bytes"], "compress_s", r["compress_s"],
              "decompress_s", r["decompress_s"], "verified", r["round_trip_ok"])
EOF
```

## 4. Re-run the experiments

These steps produce the result files above. Times are for one NVIDIA H100 PCIe (80 GB).
Compression output must be decompressed on the same GPU type with the same library versions
(see the report's Limitations).

**Data** (enwik8 is verified against its published size, MD5 and SHA-1 before every use):

```bash
bash scripts/fetch_data.sh                                     # enwik8/enwik9 -> data/canonical/
python scripts/prepare_data.py download --help                 # FineWeb-Edu + Wikipedia: download and filter
python scripts/prepare_data.py vocab --help                    # build the students' 8k vocabulary
python scripts/prepare_data.py tokenize --help                 # tokenize the training corpora
python scripts/check_wiki_overlap.py                           # overlap of the training data with enwik
```

**Students** (Table 2; about 11 hours for all five together):

```bash
python scripts/distill_scratch.py --students 100M,50M,10M,5M,1M --tokens 1.25e9 --micro-batch 32
```

**Table 3 rows** (each command compresses, decompresses in a separate process, verifies the
restored file against enwik8's size, MD5 and SHA-1, and appends one line to
`results/lm_baseline.jsonl`):

```bash
# Baseline LLM (about 81 min per direction)
python scripts/run_baseline.py enwik8 --model Qwen/Qwen3-0.6B-Base --ctx 2048 --streams 256 --device cuda

# Students (7-15 min per direction)
python scripts/run_baseline.py enwik8 --model models/distill-1M-1.25Btok/final --ctx 2048 --streams 1024 --device cuda
#   ... likewise for distill-5M, -10M, -50M, -100M

# 1M student with test-time fine-tuning (3 epochs)
python scripts/run_baseline.py enwik8 --model models/distill-1M-1.25Btok/final --ctx 2048 --streams 1024 \
    --device cuda --ttft-epochs 3 --ttft-lr 1e-2

# 1M student on a CPU (about 1 hour per direction on an Apple M4 Pro)
python scripts/run_baseline.py enwik8 --model models/distill-1M-1.25Btok/final --ctx 2048 --streams 1024 \
    --device cpu --dtype float32 --threads 12
```

The report's Table 3 rows used the float64 softmax of the time (predictor version 3). The
current default is float32 (version 4), which compresses to the same size; add
`--softmax-dtype float64` to reproduce the recorded runs exactly.

**zip / unzip** (Table 3; recorded on an Apple M4 Pro, Info-ZIP 3.0):

```bash
D=data/outputs/compression/enwik8/zip && mkdir -p $D
/usr/bin/time -p zip -9 -q -j $D/enwik8.zip data/canonical/enwik8
/usr/bin/time -p unzip -q -o $D/enwik8.zip -d $D/restored
cmp $D/restored/enwik8 data/canonical/enwik8 && echo "round trip OK"
```

**Speed sweep** (Figures 4 and 5; a few minutes each):

```bash
python scripts/bench_streams.py --model models/distill-1M-1.25Btok/final --device cuda --streams 1,4,16,64,256,1024,4096
python scripts/bench_streams.py --model Qwen/Qwen3-0.6B-Base --device cuda --streams 1,4,16,64,256
python scripts/bench_streams.py --model models/distill-1M-1.25Btok/final --device cpu --dtype float32 \
    --threads 12 --streams 1,4,16,64,256,1024,4096
```

**Fine-tuning sweep** (about 15 minutes):

```bash
python scripts/ttft_sweep.py --model models/distill-1M-1.25Btok/final --lrs 3e-4,1e-3,3e-3,1e-2 --epochs 1,2,3
```

## 5. What is and is not in the repository

| In the repository | Not in the repository (regenerate or download) |
|---|---|
| Code, scripts, tests, the report source | Datasets (`data/`): public, downloaded by the scripts above |
| Recorded results: `results/*.jsonl` | Trained model weights (`models/*/final/`): produced by `distill_scratch.py` |
| Training records: `models/distill-*/{log.jsonl,run_meta.json}` | Generated images (`results/*.png`, `*.svg`, `*.pdf`): produced by the plot scripts |
| Table and diagram sources: `results/tables/*.tex`, `results/figures/*.tex` | Compressed outputs (`data/outputs/`) |

Exact timings depend on the hardware; compressed sizes are reproducible exactly on the same
GPU type and library versions (pinned in `requirements.txt`).
