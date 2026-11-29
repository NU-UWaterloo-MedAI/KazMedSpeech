#!/usr/bin/env python
"""Seeded, hour-capped rehearsal subsets of ru/en for the Kazakh Stage-1 finetune.

kk (KSC2) stays FULL (1308 h). ru/en are capped so Kazakh stays dominant — this is
anti-forgetting *rehearsal* (retain Russian for kk-ru code-switch, English for foreign/
medical terms), not co-training. A reproducible random subset of each language's train
manifest is selected up to a target hour budget, and the original `{source,target}`
lines are written verbatim so the existing Whisper trainer consumes them unchanged.

Two-pass, streaming (bounded memory): pass 1 reads only durations; pass 2 rewrites the
selected raw lines. Selection is seeded -> identical every run and across all 3 models.

The source manifests train_asr_{ru,en}.json are read from $STAGE1_MANIFEST_DIR and the subsets
are written to $KAZMEDSPEECH_ROOT/data/manifests (see "Paths" in the README).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]                    # repository root (code)
ROOT = Path(os.environ.get("KAZMEDSPEECH_ROOT", REPO))        # data, checkpoints and results
DATA_DIR = Path(os.environ.get("STAGE1_MANIFEST_DIR", ROOT / "data" / "stage1" / "manifests"))
OUT = ROOT / "data" / "manifests"


def cap_language(lang: str, target_h: float, seed: int, out_dir: Path) -> dict:
    src = DATA_DIR / f"train_asr_{lang}.json"
    # pass 1: durations only
    durs = []
    with open(src, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                durs.append(0.0); continue
            try:
                durs.append(float(json.loads(ln)["source"].get("duration") or 0))
            except Exception:
                durs.append(0.0)
    total_h = sum(durs) / 3600

    # seeded selection up to the hour budget
    idx = list(range(len(durs)))
    random.Random(seed).shuffle(idx)
    budget = target_h * 3600
    sel, acc = set(), 0.0
    for i in idx:
        if acc >= budget:
            break
        if durs[i] <= 0:
            continue
        sel.add(i); acc += durs[i]

    # pass 2: write selected raw lines verbatim
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"train_asr_{lang}_cap{int(target_h)}h.json"
    written = 0
    with open(src, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as g:
        for i, ln in enumerate(f):
            if i in sel:
                g.write(ln if ln.endswith("\n") else ln + "\n")
                written += 1

    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"  {lang}: {written} utts / {acc/3600:.1f} h  (from {len(durs)} / {total_h:.1f} h)  -> {out.name}")
    return {"lang": lang, "file": str(out), "utts": written, "hours": round(acc / 3600, 2),
            "source_utts": len(durs), "source_hours": round(total_h, 2),
            "target_hours": target_h, "seed": seed, "sha256": sha}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ru-hours", type=float, default=250)
    ap.add_argument("--en-hours", type=float, default=200)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    print(f"Rehearsal subsets (seed={args.seed}): ru->{args.ru_hours}h  en->{args.en_hours}h")
    stats = [cap_language("ru", args.ru_hours, args.seed, args.out),
             cap_language("en", args.en_hours, args.seed, args.out)]
    (args.out / "rehearsal_subsets_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"\nwrote {args.out/'rehearsal_subsets_stats.json'}")
    print("The trainers read these files from data/manifests; audio paths stay relative to $STAGE1_AUDIO_ROOT.")


if __name__ == "__main__":
    main()
