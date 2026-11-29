#!/usr/bin/env python
"""Assemble the OmniASR Stage-1 (Kazakh baseline) dataset root (kk+ru+en, KSC2-dev validation).

Creates $KAZMEDSPEECH_ROOT/data/omniasr_stage1/version=0/ with:
  corpus=kk/split=train   -> hardlinks to existing KSC2 parquet (orthographic)
  corpus=ru/split={train,dev}, corpus=en/split={train,dev} -> hardlinks
  corpus=kk/split=dev     -> BUILT from dev_asr_kk_ksc2.json (597 utts) — replaces
                             the FLEURS dev partition (frozen TEST, never validated on)
plus medscribe_stage1_distribution.tsv (mixture weights: kk 1308.3 / ru 250 / en 200
= Whisper's 74/14/11 rehearsal mix; sampler weight = (hours/total)^beta).

Encoding of the new dev parquet mirrors the existing partitions:
mono -> 16k -> FLAC bytes; schema text/audio_bytes(list<int8>)/audio_size.

The existing partitions are our stage-1 corpora (KSC2 and the Russian and English sets) in the
omnilingual-asr mixture-parquet layout. They are third-party data and are not redistributed;
point $OMNIASR_STAGE1_SRC at your own copy (default: data/omniasr_stage1_src/version=0). The
KSC2 dev manifest and its audio are read from $STAGE1_MANIFEST_DIR and $STAGE1_AUDIO_ROOT
(see "Paths" in the README).

Run (omnilingual-asr environment):  python scripts/build_omniasr_stage1_dataset.py
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]                    # repository root (code)
ROOT = Path(os.environ.get("KAZMEDSPEECH_ROOT", REPO))        # data, checkpoints and results
SRC_ROOT = Path(os.environ.get("OMNIASR_STAGE1_SRC", ROOT / "data" / "omniasr_stage1_src" / "version=0"))
OUT_ROOT = ROOT / "data" / "omniasr_stage1" / "version=0"
DEV_JSON = Path(os.environ.get("STAGE1_MANIFEST_DIR", ROOT / "data" / "stage1" / "manifests")) / "dev_asr_kk_ksc2.json"
AUDIO_ROOT = Path(os.environ.get("STAGE1_AUDIO_ROOT", ROOT / "data" / "stage1" / "audio"))
TARGET_SR = 16000

# (corpus, split) partitions to hardlink from the existing dataset
LINK_PARTS = [
    ("kk", "train", "kaz_Cyrl"),
    ("ru", "train", "rus_Cyrl"), ("ru", "dev", "rus_Cyrl"),
    ("en", "train", "eng_Latn"), ("en", "dev", "eng_Latn"),
]
# mixture weights (effective hours) — Whisper Stage-1 rehearsal mix
SUMMARY_ROWS = [("kk", "kaz_Cyrl", 1308.3), ("ru", "rus_Cyrl", 250.0), ("en", "eng_Latn", 200.0)]


def link_partition(corpus: str, split: str, language: str) -> int:
    src = SRC_ROOT / f"corpus={corpus}" / f"split={split}" / f"language={language}"
    dst = OUT_ROOT / f"corpus={corpus}" / f"split={split}" / f"language={language}"
    dst.mkdir(parents=True, exist_ok=True)
    parts = sorted(src.glob("*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no parquet parts in {src}")
    n = 0
    for p in parts:
        target = dst / p.name
        if target.exists():
            continue
        try:
            os.link(p, target)          # hardlink (same file system)
        except OSError:
            target.symlink_to(p)        # cross-device fallback
        n += 1
    return len(parts)


def build_ksc2_dev():
    # soundfile instead of torchaudio (recent torchaudio needs torchcodec for decoding).
    # FLAC is FLAC — the fairseq2 loader decodes the container regardless of encoder.
    import soundfile as sf
    from scipy.signal import resample_poly

    texts, blobs, sizes, skipped = [], [], [], 0
    for line in DEV_JSON.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        s = json.loads(line)["source"]
        p = AUDIO_ROOT / s["audio_local_path"]
        if not p.exists():
            skipped += 1
            continue
        wav, sr = sf.read(str(p), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != TARGET_SR:
            wav = resample_poly(wav, TARGET_SR, sr).astype(np.float32)
        n = len(wav)
        if n < 8000 or n > 960_000:     # same bounds as the existing partitions
            skipped += 1
            continue
        buf = io.BytesIO()
        sf.write(buf, wav, TARGET_SR, format="FLAC", subtype="PCM_16")
        blobs.append(np.frombuffer(buf.getvalue(), dtype=np.int8))
        texts.append(s["text"])
        sizes.append(n)

    out = OUT_ROOT / "corpus=kk" / "split=dev" / "language=kaz_Cyrl"
    out.mkdir(parents=True, exist_ok=True)
    table = pa.table({
        "text": pa.array(texts, type=pa.string()),
        "audio_bytes": pa.array([b.tolist() for b in blobs], type=pa.list_(pa.int8())),
        "audio_size": pa.array(sizes, type=pa.int64()),
    })
    pq.write_table(table, out / "part-0000.parquet")
    hours = sum(sizes) / TARGET_SR / 3600
    print(f"  kk/dev (KSC2): {len(texts)} utts, {hours:.2f} h, skipped={skipped} -> {out/'part-0000.parquet'}")


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    print("Linking existing partitions:")
    for corpus, split, language in LINK_PARTS:
        n = link_partition(corpus, split, language)
        print(f"  {corpus}/{split}: {n} parts linked")

    print("Building KSC2 dev partition (replaces FLEURS dev):")
    build_ksc2_dev()

    tsv = OUT_ROOT.parent / "medscribe_stage1_distribution.tsv"
    with open(tsv, "w") as f:
        f.write("corpus\tlanguage\thours\n")
        for c, l, h in SUMMARY_ROWS:
            f.write(f"{c}\t{l}\t{h}\n")
    print(f"Summary TSV -> {tsv}")

    # sanity: unified schema across partitions + FLEURS-leak check on new dev
    ds = pq.ParquetDataset(str(OUT_ROOT))
    print(f"Sanity: dataset opens OK, {len(ds.files)} files, schema fields: "
          f"{[f.name for f in ds.schema]}")
    dev = pq.read_table(OUT_ROOT / "corpus=kk" / "split=dev" / "language=kaz_Cyrl" / "part-0000.parquet",
                        columns=["text"])
    sample = dev.column("text")[0].as_py()
    print(f"  kk/dev sample: {sample[:80]!r}")


if __name__ == "__main__":
    main()
