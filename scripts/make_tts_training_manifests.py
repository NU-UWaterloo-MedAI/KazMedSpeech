#!/usr/bin/env python
"""Training manifests for the run that adds the synthetic subset (W3_1v3).

The Whisper trainer conditions on one language token per manifest. Synthetic training
clips with a Russian sentence spoken by a Russian voice (lang_label == "rus" and
lang_code == "ru") are trained under <|ru|>; all other synthetic training clips are
trained under <|kk|>, appended to the training clips of the recorded subset.

Reads the manifests written by extract_medical_dataset.py and extract_tts_dataset.py
and writes
  data/medical/manifests/train_tts_kk.jsonl   recorded train + synthetic train, <|kk|>
  data/tts/manifests/train_ru.jsonl           synthetic train, <|ru|>
Rows are copied verbatim and keep the order of the source manifests.

Run:  python scripts/make_tts_training_manifests.py
"""
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]                    # repository root (code)
ROOT = Path(os.environ.get("KAZMEDSPEECH_ROOT", REPO))        # data, checkpoints and results
REC_TRAIN = ROOT / "data" / "medical" / "manifests" / "train.jsonl"
TTS_TRAIN = ROOT / "data" / "tts" / "manifests" / "train.jsonl"
OUT_KK = ROOT / "data" / "medical" / "manifests" / "train_tts_kk.jsonl"
OUT_RU = ROOT / "data" / "tts" / "manifests" / "train_ru.jsonl"


def main():
    recorded = [l for l in REC_TRAIN.read_text(encoding="utf-8").splitlines() if l.strip()]
    kk, ru = [], []
    for line in TTS_TRAIN.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        s = json.loads(line)["source"]
        (ru if s["lang_label"] == "rus" and s["lang_code"] == "ru" else kk).append(line)
    OUT_KK.write_text("\n".join(recorded + kk) + "\n", encoding="utf-8")
    OUT_RU.write_text("\n".join(ru) + "\n", encoding="utf-8")
    print(f"<|kk|>: {len(recorded)} recorded + {len(kk)} synthetic -> {OUT_KK}")
    print(f"<|ru|>: {len(ru)} synthetic -> {OUT_RU}")


if __name__ == "__main__":
    main()
