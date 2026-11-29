#!/usr/bin/env python
"""Whisper benchmark: FLEURS (kk / ru / en), the KSC2 development set and the KazMedSpeech splits.

  * FLEURS in 3 languages (kk, ru, en), the languages of the Kazakh-baseline training mix.
  * BATCHED inference (--batch-size, default 16) — Whisper pads all inputs to 30 s
    of mel frames, so batch generate is safe and much faster than per-file.
  * MULTI-GPU: one worker process per visible GPU (--gpus to cap); each loads the
    model once and handles its shard of all languages. Single-GPU/CPU runs inline.
  * computes WER/CER here (raw + normalized via eval/normalize.py, the
    SAME normalizer all three models are scored with).
  * per-language predictions TSV + summary.json/csv into stage1_bench/results/<run>/.
  * HF token from env (HF_TOKEN), no hardcoded secrets.

FLEURS is a test set only here — never trained or early-stopped on.
By default the language token is NOT forced; pass --force-language to condition
generation on each test set's language.

Slices (paths: see "Paths" in the README):
  kk / ru / en       FLEURS test sets: $BENCH_ASSETS/test_tsv/val_test_{kaz_kaz,rus_rus,eng_eng}.tsv
                     (columns `audio`, `text`), audio at $BENCH_ASSETS/test/<parent dir>/<file>
  kk_ksc2dev         $STAGE1_MANIFEST_DIR/dev_asr_kk_ksc2.json, audio under $STAGE1_AUDIO_ROOT
  med_test, med_dev  data/medical/manifests/{test,dev}.jsonl (scripts/extract_medical_dataset.py)
  tts_test_matched, tts_test_unseen
                     data/tts/manifests/{test_matched,test_unseen_speakers}.jsonl
                     (scripts/extract_tts_dataset.py); opt-in via --langs

Usage:
  python bench_fleurs.py --checkpoint /path/to/checkpoint-XXXX
  python bench_fleurs.py --checkpoint openai/whisper-large-v3-turbo --langs kk
  python bench_fleurs.py --checkpoint openai/whisper-tiny --limit 8   # smoke test
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]                    # repository root (code)
ROOT = Path(os.environ.get("KAZMEDSPEECH_ROOT", REPO))        # data, checkpoints and results
BENCH_ASSETS = Path(os.environ.get("BENCH_ASSETS", ROOT / "data" / "bench"))   # FLEURS test sets
TEST_TSV_PATH = BENCH_ASSETS / "test_tsv"
BASE_AUDIO_PATH = BENCH_ASSETS / "test"

DEFAULT_CHECKPOINT = "openai/whisper-large-v3-turbo"

LANG_TSV = {
    "kk": "val_test_kaz_kaz.tsv",
    "ru": "val_test_rus_rus.tsv",
    "en": "val_test_eng_eng.tsv",
}
# extra slice: KSC2 development set (stage-1 manifest, audio paths relative to STAGE1_AUDIO_ROOT)
KSC2_DEV_JSON = Path(os.environ.get("STAGE1_MANIFEST_DIR", ROOT / "data" / "stage1" / "manifests")) / "dev_asr_kk_ksc2.json"
KSC2_AUDIO_ROOT = Path(os.environ.get("STAGE1_AUDIO_ROOT", ROOT / "data" / "stage1" / "audio"))
# medical slices: extracted manifests with ABSOLUTE audio paths (see extract_medical_dataset.py)
MED_MANIFESTS = {
    "med_test": ROOT / "data" / "medical" / "manifests" / "test.jsonl",
    "med_dev": ROOT / "data" / "medical" / "manifests" / "dev.jsonl",
}
TTS_MANIFESTS = {   # test splits of the synthetic subset; opt-in via --langs
    "tts_test_matched": ROOT / "data" / "tts" / "manifests" / "test_matched.jsonl",
    "tts_test_unseen": ROOT / "data" / "tts" / "manifests" / "test_unseen_speakers.jsonl",
}
MED_MANIFESTS.update(TTS_MANIFESTS)
ALL_SLICES = list(LANG_TSV) + ["kk_ksc2dev", "med_test", "med_dev"]
OPTIONAL_SLICES = list(TTS_MANIFESTS)
WHISPER_LANG = {"kk_ksc2dev": "kk", "med_test": "kk", "med_dev": "kk",
                "tts_test_matched": "kk", "tts_test_unseen": "kk"}  # generate() lang per slice


def load_normalizer():
    spec = importlib.util.spec_from_file_location("kk_normalize", REPO / "eval" / "normalize.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.normalize_kk, mod.NORMALIZER_VERSION


def wer_cer(refs, hyps):
    import evaluate
    wer = evaluate.load("wer").compute(predictions=hyps, references=refs) * 100
    cer = evaluate.load("cer").compute(predictions=hyps, references=refs) * 100
    return round(wer, 2), round(cer, 2)


def collect_items(langs, limit=0):
    """[(lang, idx, audio_path, ref)] for every test utterance with audio on disk."""
    items, missing = [], {}
    for lang in langs:
        m = 0
        if lang in MED_MANIFESTS:
            n = 0
            for line in MED_MANIFESTS[lang].read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                s = json.loads(line)["source"]
                p = Path(s["audio_local_path"])       # absolute in medical manifests
                if p.exists():
                    items.append((lang, n, str(p), str(s["text"])))
                else:
                    m += 1
                n += 1
                if limit and n >= limit:
                    break
            missing[lang] = m
            print(f"  {lang}: {n - m} utts ({m} missing audio)")
            continue
        if lang == "kk_ksc2dev":
            n = 0
            for line in KSC2_DEV_JSON.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                s = json.loads(line)["source"]
                p = KSC2_AUDIO_ROOT / s["audio_local_path"]
                if p.exists():
                    items.append((lang, n, str(p), str(s["text"])))
                else:
                    m += 1
                n += 1
                if limit and n >= limit:
                    break
            missing[lang] = m
            print(f"  {lang}: {n - m} utts ({m} missing audio)")
            continue
        df = pd.read_csv(TEST_TSV_PATH / LANG_TSV[lang], delimiter="\t", low_memory=False)
        if limit:
            df = df.head(limit)
        for idx, row in df.iterrows():
            src = str(row["audio"])
            p = BASE_AUDIO_PATH / os.path.basename(os.path.dirname(src)) / os.path.basename(src)
            if p.exists():
                items.append((lang, int(idx), str(p), str(row["text"])))
            else:
                m += 1
        missing[lang] = m
        print(f"  {lang}: {len(df) - m} utts ({m} missing audio)")
    return items, missing


def run_shard(device, checkpoint, items, batch_size, force_language, progress_tag=""):
    """Transcribe items on one device. Returns [(lang, idx, audio_name, ref, hyp)]."""
    import torch
    import librosa
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    from tqdm import tqdm

    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    token = os.environ.get("HF_TOKEN") or None
    processor = AutoProcessor.from_pretrained(checkpoint, token=token)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        checkpoint, torch_dtype=dtype, low_cpu_mem_usage=True,
        use_safetensors=True, token=token,
    ).to(device)
    model.eval()

    # batch same-language items together (language conditioning is per-batch);
    # sort by file size so batch decode steps stay similar
    by_lang = {}
    for it in items:
        by_lang.setdefault(it[0], []).append(it)
    out = []
    for lang, group in by_lang.items():
        group.sort(key=lambda it: os.path.getsize(it[2]))
        for i in tqdm(range(0, len(group), batch_size),
                      desc=f"{progress_tag}{lang}", position=0, leave=True):
            chunk = group[i:i + batch_size]
            audios = [librosa.load(p, sr=16000)[0] for _, _, p, _ in chunk]
            feats = processor.feature_extractor(
                audios, sampling_rate=16000, return_tensors="pt"
            ).input_features.to(device).to(dtype)
            gen_kwargs = {"task": "transcribe"}
            if force_language:
                gen_kwargs["language"] = WHISPER_LANG.get(lang, lang)
            with torch.no_grad():
                ids = model.generate(feats, **gen_kwargs)
            hyps = processor.batch_decode(ids, skip_special_tokens=True)
            out.extend((lang, idx, os.path.basename(p), ref, hyp.strip())
                       for (lang, idx, p, ref), hyp in zip(chunk, hyps))
    return out


def _worker(rank, device, checkpoint, items, batch_size, force_language, tmp_dir):
    """Spawned per GPU; writes its rows to a parquet shard (avoids big IPC payloads)."""
    rows = run_shard(device, checkpoint, items, batch_size, force_language,
                     progress_tag=f"gpu{rank}:")
    pd.DataFrame(rows, columns=["lang", "idx", "audio", "ref", "pred"]) \
        .to_parquet(Path(tmp_dir) / f"shard_{rank}.parquet")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--langs", nargs="+", default=ALL_SLICES, choices=ALL_SLICES + OPTIONAL_SLICES)
    ap.add_argument("--force-language", action="store_true",
                    help="condition generation on the test language token (default: off, like the original bench)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gpus", type=int, default=0, help="max GPUs to use (0 = all visible)")
    ap.add_argument("--limit", type=int, default=0, help="cap utts per language (smoke test)")
    ap.add_argument("--out", default=str(ROOT / "stage1_bench" / "results"))
    args = ap.parse_args()

    import torch
    normalize, norm_ver = load_normalizer()

    n_gpus = torch.cuda.device_count()
    if args.gpus:
        n_gpus = min(n_gpus, args.gpus)

    print(f"checkpoint={args.checkpoint}\n"
          f"gpus={n_gpus or 'CPU'} batch_size={args.batch_size} "
          f"force_language={args.force_language} normalizer={norm_ver}")
    items, missing = collect_items(args.langs, args.limit)
    if not items:
        print("No test items found."); return

    t0 = time.time()
    if n_gpus > 1:
        import torch.multiprocessing as mp
        import tempfile
        with tempfile.TemporaryDirectory(prefix="bench_fleurs_") as tmp_dir:
            shards = [items[r::n_gpus] for r in range(n_gpus)]   # round-robin: balanced langs
            procs = []
            ctx = mp.get_context("spawn")
            for r in range(n_gpus):
                p = ctx.Process(target=_worker, args=(
                    r, f"cuda:{r}", args.checkpoint, shards[r],
                    args.batch_size, args.force_language, tmp_dir))
                p.start(); procs.append(p)
            for p in procs:
                p.join()
            if any(p.exitcode != 0 for p in procs):
                raise RuntimeError(f"worker exit codes: {[p.exitcode for p in procs]}")
            df = pd.concat([pd.read_parquet(f) for f in sorted(Path(tmp_dir).glob("shard_*.parquet"))])
    else:
        device = "cuda:0" if n_gpus == 1 else "cpu"
        rows = run_shard(device, args.checkpoint, items, args.batch_size, args.force_language)
        df = pd.DataFrame(rows, columns=["lang", "idx", "audio", "ref", "pred"])
    elapsed = time.time() - t0

    df = df.sort_values(["lang", "idx"])
    # tag = run-dir + checkpoint (bare "checkpoint-N" collides across phase A/B runs)
    ckpt_norm = os.path.normpath(args.checkpoint)
    base = os.path.basename(ckpt_norm).replace("/", "_")
    parent = os.path.basename(os.path.dirname(ckpt_norm))
    ckpt_tag = f"{parent}_{base}" if base.startswith("checkpoint-") and parent else base
    # forced vs auto runs must not overwrite each other
    out_dir = Path(args.out) / f"{ckpt_tag}__{'forced' if args.force_language else 'auto'}"
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for lang in args.langs:
        sub = df[df["lang"] == lang]
        if not len(sub):
            continue
        sub[["audio", "ref", "pred"]].to_csv(out_dir / f"preds_{lang}.tsv", sep="\t", index=False)
        refs, hyps = sub["ref"].tolist(), sub["pred"].tolist()
        wer_raw, cer_raw = wer_cer(refs, hyps)
        wer_n, cer_n = wer_cer([normalize(r) for r in refs], [normalize(h) for h in hyps])
        summaries.append({"lang": lang, "n": len(sub), "missing": missing.get(lang, 0),
                          "wer_raw": wer_raw, "cer_raw": cer_raw,
                          "wer_norm": wer_n, "cer_norm": cer_n,
                          "preds": str(out_dir / f"preds_{lang}.tsv")})

    meta = {"checkpoint": args.checkpoint, "force_language": args.force_language,
            "normalizer": norm_ver, "batch_size": args.batch_size, "gpus": n_gpus,
            "elapsed_sec": round(elapsed, 1),
            "utts_per_sec": round(len(df) / elapsed, 2), "results": summaries}
    (out_dir / "summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    pd.DataFrame(summaries).to_csv(out_dir / "summary.csv", index=False)

    print(f"\n{'='*64}\n{'lang':<6}{'n':>6}{'WER':>9}{'CER':>9}{'WER_n':>9}{'CER_n':>9}")
    for s in summaries:
        print(f"{s['lang']:<6}{s['n']:>6}{s['wer_raw']:>9}{s['cer_raw']:>9}"
              f"{s['wer_norm']:>9}{s['cer_norm']:>9}")
    print(f"{'='*64}\n{len(df)} utts in {elapsed:.0f}s "
          f"({len(df)/elapsed:.1f} utt/s on {n_gpus or 'CPU'} gpu(s)) -> {out_dir}")


if __name__ == "__main__":
    main()
