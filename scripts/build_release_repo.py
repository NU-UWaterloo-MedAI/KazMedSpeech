#!/usr/bin/env python
"""Package the dataset release on the Hugging Face Hub: one dataset repo, two subsets.

  recorded  (default)  train (31,891 clips) / dev / test (consensus references)
                       audio = 16 kHz mono 16-bit PCM WAV (as described in Data Records)
                       fields: audio, transcription, duration, medical_notations,
                               medical_domain, dominant_language, is_code_switched_russian
  synthetic            train / dev / test_matched / test_unseen_speakers
                       audio = 24 kHz as generated
                       fields: clip_id, audio, transcription, duration, drug, lang_code,
                               lang_label, voice, gender, emotion, rendering

The inputs are our pre-release working files under $KAZMEDSPEECH_ROOT/data: the manifests of the
recorded clips (train_v3.jsonl is the released training split; dev/test with the consensus
references of build_consensus_refs.py) and the parquet files of the synthetic clips as generated.
They are not part of the public release, so the script documents how the release was packaged
rather than something to re-run from the public data.

usage:  build_release_repo.py --dry-run          # build 3 rows per split locally, print schema
        build_release_repo.py --push             # build everything and push (repository is created private)
        build_release_repo.py --push --only recorded   # rebuild and push one subset
"""
import argparse
import io
import json
import re
import os
from pathlib import Path

R = Path(os.environ.get("KAZMEDSPEECH_ROOT", Path(__file__).resolve().parents[1]))   # data root
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_DATASETS_CACHE", str(R / "data" / "release_cache"))

import datasets
import soundfile as sf
from datasets import Audio, Dataset, DatasetDict, Features, Value

MAN = R / "data" / "medical" / "manifests"
TTS = R / "data" / "tts" / "hf" / "data"
REPO = "NU-UWaterloo-MedAI/KazMedSpeech"
TOKEN = os.environ.get("HF_TOKEN")

REC_SPLITS = {"train": MAN / "train_v3.jsonl", "dev": MAN / "dev_consensus.jsonl", "test": MAN / "test_consensus.jsonl"}
REC_FEATURES = Features({
    "audio": Audio(sampling_rate=16000),
    "transcription": Value("string"),
    "duration": Value("float32"),
    "medical_notations": Value("string"),
    "medical_domain": Value("string"),
    "dominant_language": Value("string"),
    "is_code_switched_russian": Value("bool"),
})
TTS_SPLITS = {"train": "train", "dev": "dev", "test_matched": "test_matched", "test_unseen_speakers": "test_unseen_spk"}


def recorded_rows(path, limit=None):
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            s = json.loads(line)["source"]
            y, sr = sf.read(s["audio_local_path"], dtype="int16")
            assert sr == 16000, (s["audio_local_path"], sr)
            buf = io.BytesIO()
            sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
            yield {
                "audio": {"bytes": buf.getvalue(), "path": Path(s["audio_local_path"]).with_suffix(".wav").name},
                "transcription": s["text"],
                "duration": round(len(y) / sr, 2),
                "medical_notations": s.get("medical_notations") or "",
                "medical_domain": s.get("medical_domain") or "",
                "dominant_language": s.get("dominant_language") or "",
                "is_code_switched_russian": bool(s.get("is_code_switched_russian")),
            }


def build_recorded(limit=None):
    return DatasetDict({
        name: Dataset.from_generator(recorded_rows, gen_kwargs={"path": str(p), "limit": limit},
                                     features=REC_FEATURES)
        for name, p in REC_SPLITS.items()})


# Label fix: the Russian template "Принимайте <drug> три раза в день" was generated under the Kazakh
# prompt and labelled `kaz` (330 clips). It is Russian, or code-switched when the drug name is Kazakh.
RU_TEMPLATE = re.compile(r"^Принимайте .+ три раза в день$")
KAZAKH_LETTERS = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")


def fix_lang_label(text, label):
    if label == "kaz" and RU_TEMPLATE.match(text):
        return "mixed" if any(c in KAZAKH_LETTERS for c in text) else "rus"
    return label


def build_synthetic(limit=None):
    out = {}
    for name, src in TTS_SPLITS.items():
        files = sorted(str(f) for f in TTS.glob(f"{src}-*.parquet"))
        ds = datasets.load_dataset("parquet", data_files=files, split="train")
        if limit is not None:
            ds = ds.select(range(min(limit, len(ds))))
        ds = ds.rename_columns({"text": "transcription", "duration_seconds": "duration"})
        ds = ds.map(lambda b: {"duration": [round(x, 2) for x in b["duration"]]}, batched=True)
        ds = ds.cast_column("duration", Value("float32"))                 # same type as `recorded`
        ds = ds.map(lambda b: {"lang_label": [fix_lang_label(t, l) for t, l in zip(b["transcription"], b["lang_label"])]},
                    batched=True)
        cols = ["clip_id", "audio", "transcription", "duration", "drug", "lang_code", "lang_label",
                "voice", "gender", "emotion", "rendering"]
        out[name] = ds.select_columns(cols)
    return DatasetDict(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--only", choices=["recorded", "synthetic"])
    a = ap.parse_args()
    limit = 3 if a.dry_run else None
    rec = build_recorded(limit) if a.only != "synthetic" else None
    syn = build_synthetic(limit) if a.only != "recorded" else None
    for name, dd in (("recorded", rec), ("synthetic", syn)):
        if dd is None:
            continue
        print(f"== {name}: " + ", ".join(f"{k} {len(v)}" for k, v in dd.items()))
        print("   features:", {k: str(v) for k, v in dd[next(iter(dd))].features.items()})
    if a.dry_run and rec is not None:
        r = rec["test"][0]
        print("   sample recorded/test:", {k: (v if k != "audio" else f"{v['sampling_rate']} Hz, {len(v['array'])} samples")
                                          for k, v in r.items()})
    if a.dry_run and syn is not None:
        s = syn["test_unseen_speakers"][0]
        print("   sample synthetic/test_unseen_speakers:", {k: (v if k != "audio" else f"{v['sampling_rate']} Hz")
                                                           for k, v in s.items()})
    if a.push and rec is not None:
        rec.push_to_hub(REPO, config_name="recorded", set_default=True, private=True, token=TOKEN,
                        max_shard_size="500MB", commit_message="recorded subset")
        print("pushed recorded", flush=True)
    if a.push and syn is not None:
        syn.push_to_hub(REPO, config_name="synthetic", private=True, token=TOKEN,
                        max_shard_size="500MB", commit_message="synthetic subset")
        print("pushed synthetic", flush=True)
    if a.push:
        print("DONE", flush=True)


if __name__ == "__main__":
    main()
