#!/usr/bin/env python
"""KazMedSpeech `synthetic` subset (parquet) -> 16 kHz FLAC + trainer manifests.

Download the dataset first (run from $KAZMEDSPEECH_ROOT, by default the repository root):
  huggingface-cli download NU-UWaterloo-MedAI/KazMedSpeech --repo-type dataset --local-dir data/hf
Reads data/hf/synthetic/{split}-*.parquet (24 kHz mono, HF Audio struct), resamples to
16 kHz (soxr via librosa), writes data/tts/audio/{split}/{clip_id}.flac and
data/tts/manifests/{split}.jsonl in the same {"source": {...}} format as the manifests of
the recorded subset (`transcription` becomes `text`). `medical_notations` is set to the
clip's `drug` field so the medical-term metric scores drug-name recall on the synthetic
test splits.

Splits: train, dev, test_matched, test_unseen_speakers.

Run:  python scripts/extract_tts_dataset.py [split ...]
"""
import glob
import io
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import librosa
import pyarrow.parquet as pq
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]                    # repository root (code)
ROOT = Path(os.environ.get("KAZMEDSPEECH_ROOT", REPO))        # data, checkpoints and results
HF_DATA = ROOT / "data" / "hf" / "synthetic"
OUT = ROOT / "data" / "tts"
SR = 16000
META_COLS = ["clip_id", "transcription", "lang_code", "lang_label", "drug", "voice", "gender",
             "emotion", "rendering"]
SPLITS = ["train", "dev", "test_matched", "test_unseen_speakers"]


def encode_one(args):
    """Decode audio bytes -> resample to 16 kHz -> FLAC. Returns duration (s) or None."""
    audio_bytes, out_path = args
    try:
        if os.path.exists(out_path):
            return sf.info(out_path).duration
        y, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
        tmp = out_path + ".tmp"
        sf.write(tmp, y, SR, format="FLAC", subtype="PCM_16")
        os.replace(tmp, out_path)
        return len(y) / SR
    except Exception as e:
        print(f"  ! {out_path}: {e}", flush=True)
        return None


def extract_split(split, pool):
    files = sorted(glob.glob(str(HF_DATA / f"{split}-*.parquet")))
    if not files:
        print(f"{split}: no parquet files found", flush=True)
        return
    audio_dir = OUT / "audio" / split
    audio_dir.mkdir(parents=True, exist_ok=True)
    man_dir = OUT / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    man_path = man_dir / f"{split}.jsonl"
    tmp_man = man_path.with_suffix(".jsonl.tmp")
    n = n_fail = 0
    dur_sum = 0.0
    with open(tmp_man, "w", encoding="utf-8") as mf:
        for f in files:
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=256, columns=["audio"] + META_COLS):
                metas = {c: batch.column(c).to_pylist() for c in META_COLS}
                audios = batch.column("audio").to_pylist()
                paths = [str(audio_dir / f"{cid}.flac") for cid in metas["clip_id"]]
                durs = pool.map(encode_one, [(a["bytes"], p) for a, p in zip(audios, paths)])
                for i, (p, d) in enumerate(zip(paths, durs)):
                    if d is None:
                        n_fail += 1
                        continue
                    src = {("text" if c == "transcription" else c): metas[c][i] for c in META_COLS}
                    src.update({"audio_local_path": p, "duration": round(d, 3),
                                "medical_notations": src.get("drug") or ""})
                    mf.write(json.dumps({"source": src}, ensure_ascii=False) + "\n")
                    n += 1
                    dur_sum += d
    os.replace(tmp_man, man_path)
    print(f"{split}: {n} clips, {dur_sum/3600:.2f} h, {n_fail} failed -> {man_path}", flush=True)


def main():
    splits = sys.argv[1:] or SPLITS
    with Pool(min(32, os.cpu_count() or 8)) as pool:
        for split in splits:
            extract_split(split, pool)


if __name__ == "__main__":
    main()
