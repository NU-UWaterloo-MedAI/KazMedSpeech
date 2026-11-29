#!/usr/bin/env python
"""KazMedSpeech `recorded` subset (parquet) -> FLAC files + trainer manifests.

Download the dataset first (run from $KAZMEDSPEECH_ROOT, by default the repository root):
  huggingface-cli download NU-UWaterloo-MedAI/KazMedSpeech --repo-type dataset --local-dir data/hf
This script reads data/hf/recorded/{train,dev,test}-*.parquet and writes
data/medical/audio/<split>/<clip>.flac and data/medical/manifests/<split>.jsonl.

One extraction serves everything downstream:
  * bench slices (med_test / med_dev) for all three model benches,
  * TRAINING manifests in the exact Whisper-trainer JSONL shape
    ({"source": {audio_local_path, text, duration, ...}}) our trainers read,
  * metadata (code-switch flag, medical_notations, domain) kept inside `source`
    for slicing and the medical-term error metric.

Audio: parquet embeds 16kHz mono WAV bytes -> re-encoded FLAC (~half the disk).
Files keep the clip names of the release (train_000000, dev_000000, ...).
`audio_local_path` is ABSOLUTE (the trainers pass absolute paths through).
Resumable: existing FLACs are skipped. Parallel (default 16 workers), no GPU.

Run:  python scripts/extract_medical_dataset.py [--splits train dev test] [--workers 16]
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]                    # repository root (code)
ROOT = Path(os.environ.get("KAZMEDSPEECH_ROOT", REPO))        # data, checkpoints and results
HF_DATA = ROOT / "data" / "hf" / "recorded"
OUT = ROOT / "data" / "medical"
META_COLS = ["transcription", "duration", "medical_notations",
             "medical_domain", "dominant_language", "is_code_switched_russian"]


def encode_one(args):
    """Decode WAV bytes -> write FLAC. Runs in worker."""
    wav_bytes, out_path = args
    try:
        if os.path.exists(out_path):
            return True
        y, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        tmp = out_path + ".tmp"
        sf.write(tmp, y, sr, format="FLAC", subtype="PCM_16")
        os.replace(tmp, out_path)
        return True
    except Exception as e:
        print(f"  ! {out_path}: {e}")
        return False


def extract_split(split, workers):
    files = sorted(glob.glob(str(HF_DATA / f"{split}-*.parquet")))
    if not files:
        raise SystemExit(f"no {split}-*.parquet in {HF_DATA} (download the dataset first, see the docstring)")
    audio_dir = OUT / "audio" / split
    audio_dir.mkdir(parents=True, exist_ok=True)
    man_dir = OUT / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    man_path = man_dir / f"{split}.jsonl"
    tmp_man = man_path.with_suffix(".jsonl.tmp")

    n = 0
    n_fail = 0
    dur_sum = 0.0
    with open(tmp_man, "w", encoding="utf-8") as mf:
        for f in files:
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=256, columns=["audio"] + META_COLS):
                metas = {c: batch.column(c).to_pylist() for c in META_COLS}
                audios = batch.column("audio").to_pylist()   # {'bytes':..., 'path':...}
                jobs, rows = [], []
                for i, a in enumerate(audios):
                    uid = Path(a["path"]).stem               # clip name of the release
                    out_path = str(audio_dir / f"{uid}.flac")
                    jobs.append((a["bytes"], out_path))
                    rows.append({
                        "source": {
                            "audio_local_path": out_path,
                            "text": metas["transcription"][i],
                            "duration": round(float(metas["duration"][i]), 2),
                            "medical_notations": metas["medical_notations"][i],
                            "medical_domain": metas["medical_domain"][i],
                            "dominant_language": metas["dominant_language"][i],
                            "is_code_switched_russian": bool(metas["is_code_switched_russian"][i]),
                        }
                    })
                with Pool(workers) as pool:
                    ok = pool.map(encode_one, jobs, chunksize=16)
                for row, good in zip(rows, ok):
                    if good:
                        mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                        dur_sum += row["source"]["duration"]
                    else:
                        n_fail += 1
                n += len(audios)
            print(f"  {split}: {n} clips processed ({dur_sum/3600:.1f} h) [{Path(f).name}]")
    os.replace(tmp_man, man_path)
    print(f"DONE {split}: {n - n_fail} ok / {n_fail} failed, {dur_sum/3600:.1f} h -> {man_path}")
    return {"split": split, "clips": n - n_fail, "failed": n_fail, "hours": round(dur_sum / 3600, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["test", "dev", "train"],
                    help="order matters: test/dev first so benches unblock before train finishes")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    stats = [extract_split(s, args.workers) for s in args.splits]
    (OUT / "manifests" / "extract_stats.json").write_text(json.dumps(stats, indent=2))
    print("\nAll done:", stats)


if __name__ == "__main__":
    main()
