#!/usr/bin/env python
"""KazMedSpeech manifests -> OmniASR mixture-parquet dataset (for the O2/O3 runs).

Reads $KAZMEDSPEECH_ROOT/data/medical/manifests/{train,dev}.jsonl (absolute FLAC paths,
16 kHz mono — produced by extract_medical_dataset.py) and writes
  data/omniasr_medical_v3/version=0/corpus=med/split={train,dev}/language=kaz_Cyrl/part-*.parquet
with the omnilingual-asr mixture-parquet schema: text / audio_bytes (list<int8>) / audio_size.

Audio bytes are the FLAC files verbatim (already 16 kHz mono — no re-encode), so this
is I/O-bound and fast. Text is orthographic (as in the Kazakh baseline recipe, written_v2 tokenizer).
Also writes the mixture summary TSV (single corpus -> weight is moot but required).

Run (omnilingual-asr environment):  python scripts/build_omniasr_medical_dataset.py
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]                    # repository root (code)
ROOT = Path(os.environ.get("KAZMEDSPEECH_ROOT", REPO))        # data, checkpoints and results
MED = ROOT / "data" / "medical"
OUT_ROOT = ROOT / "data" / "omniasr_medical_v3" / "version=0"
CHUNK = 5000
MIN_SAMPLES, MAX_SAMPLES = 8000, 960_000     # same bounds as the stage-1 partitions


def write_chunk(texts, blobs, sizes, split, part_idx):
    out = OUT_ROOT / "corpus=med" / f"split={split}" / "language=kaz_Cyrl"
    out.mkdir(parents=True, exist_ok=True)
    table = pa.table({
        "text": pa.array(texts, type=pa.string()),
        "audio_bytes": pa.array(blobs, type=pa.list_(pa.int8())),
        "audio_size": pa.array(sizes, type=pa.int64()),
    })
    pq.write_table(table, out / f"part-{part_idx:04d}.parquet")


def convert(split, manifest_override=None):
    man = Path(manifest_override) if manifest_override else MED / "manifests" / f"{split}.jsonl"
    texts, blobs, sizes = [], [], []
    part = n = skipped = 0
    hours = 0.0
    for line in man.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        s = json.loads(line)["source"]
        p = Path(s["audio_local_path"])
        info = sf.info(str(p))
        n_samples = info.frames
        if not (MIN_SAMPLES <= n_samples <= MAX_SAMPLES) or info.samplerate != 16000:
            skipped += 1
            continue
        blobs.append(np.frombuffer(p.read_bytes(), dtype=np.int8))
        texts.append(s["text"])
        sizes.append(n_samples)
        hours += n_samples / 16000 / 3600
        n += 1
        if len(texts) >= CHUNK:
            write_chunk(texts, blobs, sizes, split, part)
            part += 1
            texts, blobs, sizes = [], [], []
    if texts:
        write_chunk(texts, blobs, sizes, split, part)
        part += 1
    print(f"  {split}: {n} clips ({hours:.1f} h), {part} parts, skipped={skipped}")
    return hours


def main():
    global OUT_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-manifest", default=None, help="override train manifest path")
    ap.add_argument("--out-root", default=None, help="override output version=0 root")
    args = ap.parse_args()
    if args.out_root:
        OUT_ROOT = Path(args.out_root)
    print("Converting medical manifests -> OmniASR parquet:")
    train_h = convert("train", args.train_manifest)
    convert("dev")
    tsv = OUT_ROOT.parent / "medscribe_medical_distribution.tsv"
    tsv.write_text(f"corpus\tlanguage\thours\nmed\tkaz_Cyrl\t{train_h:.1f}\n")
    print(f"summary TSV -> {tsv}")
    ds = pq.ParquetDataset(str(OUT_ROOT))
    print(f"sanity: dataset opens, {len(ds.files)} files, fields "
          f"{[f.name for f in ds.schema]}")


if __name__ == "__main__":
    main()
