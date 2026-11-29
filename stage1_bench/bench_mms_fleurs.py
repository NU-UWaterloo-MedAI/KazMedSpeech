#!/usr/bin/env python
"""MMS benchmark: FLEURS kk/ru/en, the KSC2 development set and the KazMedSpeech splits.

Same slices, shared normalizer and results layout as the Whisper/OmniASR benches
(bench_fleurs.py lists where each slice is read from), so rows are directly comparable.

MMS specifics:
  * per-language ADAPTER + vocab: model.load_adapter(<iso3>) + tokenizer.set_target_lang
    — switched once per slice. There is NO auto/LID mode; every row is inherently
    "forced" (results directories carry the suffix __forced).
  * CTC greedy decode; output is lowercase/unpunctuated by vocab construction, so
    raw WER vs orthographic refs is inflated — wer_norm is the comparable number.
  * one worker process per visible GPU; duration-sorted consecutive batches.

Run in the Whisper/MMS environment (PyTorch + Transformers):
  python bench_mms_fleurs.py --batch-size 32
  python bench_mms_fleurs.py --checkpoint checkpoints/M3v3_mms_staged_medical --slices med_test med_dev
First run downloads facebook/mms-1b-all (~3.9 GB) into the HF cache.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]                    # repository root (code)
ROOT = Path(os.environ.get("KAZMEDSPEECH_ROOT", REPO))        # data, checkpoints and results
BENCH_ASSETS = Path(os.environ.get("BENCH_ASSETS", ROOT / "data" / "bench"))   # FLEURS test sets
TEST_TSV_PATH = BENCH_ASSETS / "test_tsv"
BASE_AUDIO_PATH = BENCH_ASSETS / "test"
KSC2_DEV_JSON = Path(os.environ.get("STAGE1_MANIFEST_DIR", ROOT / "data" / "stage1" / "manifests")) / "dev_asr_kk_ksc2.json"
KSC2_AUDIO_ROOT = Path(os.environ.get("STAGE1_AUDIO_ROOT", ROOT / "data" / "stage1" / "audio"))

FLEURS_TSV = {"kk": "val_test_kaz_kaz.tsv", "ru": "val_test_rus_rus.tsv", "en": "val_test_eng_eng.tsv"}
MED_MANIFESTS = {
    "med_test": ROOT / "data" / "medical" / "manifests" / "test.jsonl",
    "med_dev": ROOT / "data" / "medical" / "manifests" / "dev.jsonl",
}
MMS_LANG = {"kk": "kaz", "ru": "rus", "en": "eng", "kk_ksc2dev": "kaz",
            "med_test": "kaz", "med_dev": "kaz"}   # ISO-639-3 adapter ids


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


def collect_slice(name, limit=0):
    """[(audio_path, ref)] for one eval slice (same sources as the other benches)."""
    import pandas as pd
    items = []
    if name in FLEURS_TSV:
        df = pd.read_csv(TEST_TSV_PATH / FLEURS_TSV[name], delimiter="\t", low_memory=False)
        if limit:
            df = df.head(limit)
        for _, row in df.iterrows():
            src = str(row["audio"])
            p = BASE_AUDIO_PATH / os.path.basename(os.path.dirname(src)) / os.path.basename(src)
            if p.exists():
                items.append((str(p), str(row["text"])))
    elif name == "kk_ksc2dev":
        for line in KSC2_DEV_JSON.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            s = json.loads(line)["source"]
            p = KSC2_AUDIO_ROOT / s["audio_local_path"]
            if p.exists():
                items.append((str(p), str(s["text"])))
            if limit and len(items) >= limit:
                break
    elif name in MED_MANIFESTS:
        for line in MED_MANIFESTS[name].read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            s = json.loads(line)["source"]
            p = Path(s["audio_local_path"])           # absolute in medical manifests
            if p.exists():
                items.append((str(p), str(s["text"])))
            if limit and len(items) >= limit:
                break
    return items


def run_shard(model_id, items, batch_size, tag="", checkpoint=None):
    """Transcribe [(slice, idx, path, ref, dur)] on this process's GPU.
    Items are duration-sorted; slices grouped so the adapter switches once each."""
    import torch
    import librosa
    from tqdm import tqdm
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    src = checkpoint or model_id
    processor = AutoProcessor.from_pretrained(src)
    model = Wav2Vec2ForCTC.from_pretrained(src, torch_dtype=dtype).to(device).eval()

    by_slice = {}
    for it in items:
        by_slice.setdefault(it[0], []).append(it)

    out = []
    for sl, group in by_slice.items():
        lang = MMS_LANG[sl]
        if checkpoint:
            # finetuned checkpoint: the (finetuned) kaz pathway is baked into the saved
            # weights and the dir has no per-language adapter files — never switch
            # adapters. ru/en slices, if requested, are decoded THROUGH that kaz
            # pathway (the 3-lang full-FT model was trained for this; kaz vocab spells
            # both). For kk-only finetunes, request only kk slices.
            if lang != "kaz":
                print(f"  note: decoding slice {sl} through the finetuned kaz pathway")
        else:
            processor.tokenizer.set_target_lang(lang)
            model.load_adapter(lang)
            model.to(device).to(dtype)
        for i in tqdm(range(0, len(group), batch_size), desc=f"{tag}{sl}[{lang}]", leave=True):
            chunk = group[i:i + batch_size]
            audios = [librosa.load(p, sr=16000)[0] for _, _, p, _, _ in chunk]
            inputs = processor(audios, sampling_rate=16000, return_tensors="pt", padding=True)
            inputs = {k: v.to(device).to(dtype) if v.dtype.is_floating_point else v.to(device)
                      for k, v in inputs.items()}
            with torch.no_grad():
                logits = model(**inputs).logits
            ids = torch.argmax(logits, dim=-1)
            hyps = processor.batch_decode(ids)
            out.extend((c[0], c[1], os.path.basename(c[2]), c[3], (h or "").strip())
                       for c, h in zip(chunk, hyps))
    return out


def _worker(rank, physical_gpu, model_id, items, batch_size, tmp_dir, checkpoint):
    os.environ["CUDA_VISIBLE_DEVICES"] = physical_gpu
    import pandas as pd
    rows = run_shard(model_id, items, batch_size, tag=f"gpu{physical_gpu}:", checkpoint=checkpoint)
    pd.DataFrame(rows, columns=["slice", "idx", "audio", "ref", "pred"]) \
        .to_parquet(Path(tmp_dir) / f"shard_{rank}.parquet")


def visible_gpus():
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        return [g for g in env.split(",") if g.strip() != ""]
    try:
        import torch
        return [str(i) for i in range(torch.cuda.device_count())]
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="facebook/mms-1b-all")
    ap.add_argument("--checkpoint", default=None,
                    help="local finetuned model dir (HF format) to load instead of the hub model")
    ap.add_argument("--slices", nargs="+", default=["kk", "ru", "en", "kk_ksc2dev"],
                    choices=["kk", "ru", "en", "kk_ksc2dev", "med_test", "med_dev"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--gpus", type=int, default=0, help="max GPUs (0 = all visible)")
    ap.add_argument("--limit", type=int, default=0, help="cap utts per slice (smoke test)")
    ap.add_argument("--out", default=str(ROOT / "stage1_bench" / "results"))
    args = ap.parse_args()

    import pandas as pd
    import soundfile as sf

    normalize, norm_ver = load_normalizer()
    gpus = visible_gpus()
    if args.gpus:
        gpus = gpus[:args.gpus]
    print(f"model={args.model} checkpoint={args.checkpoint} batch={args.batch_size} "
          f"gpus={gpus or 'CPU'} normalizer={norm_ver} (adapter-forced by construction)")

    items = []
    for sl in args.slices:
        n0 = len(items)
        for idx, (p, ref) in enumerate(collect_slice(sl, args.limit)):
            items.append((sl, idx, p, ref, sf.info(p).duration))
        print(f"  {sl}: {len(items) - n0} utts")
    if not items:
        print("No test items found."); return
    items.sort(key=lambda it: it[4])
    total_audio = sum(it[4] for it in items)

    t0 = time.time()
    if len(gpus) > 1:
        import multiprocessing as mp
        import tempfile
        with tempfile.TemporaryDirectory(prefix="bench_mms_") as tmp_dir:
            shards = [items[r::len(gpus)] for r in range(len(gpus))]
            ctx = mp.get_context("spawn")
            procs = []
            for r, g in enumerate(gpus):
                p = ctx.Process(target=_worker, args=(
                    r, g, args.model, shards[r], args.batch_size, tmp_dir, args.checkpoint))
                p.start(); procs.append(p)
            for p in procs:
                p.join()
            if any(p.exitcode != 0 for p in procs):
                raise RuntimeError(f"worker exit codes: {[p.exitcode for p in procs]}")
            df = pd.concat([pd.read_parquet(f) for f in sorted(Path(tmp_dir).glob("shard_*.parquet"))])
    else:
        rows = run_shard(args.model, items, args.batch_size, checkpoint=args.checkpoint)
        df = pd.DataFrame(rows, columns=["slice", "idx", "audio", "ref", "pred"])
    elapsed = time.time() - t0

    df = df.sort_values(["slice", "idx"])
    tag = os.path.basename(os.path.normpath(args.checkpoint)) if args.checkpoint \
        else args.model.replace("/", "_")
    out_dir = Path(args.out) / f"{tag}__forced"
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for sl in args.slices:
        sub = df[df["slice"] == sl]
        if not len(sub):
            continue
        sub[["audio", "ref", "pred"]].to_csv(out_dir / f"preds_{sl}.tsv", sep="\t", index=False)
        refs, hyps = sub["ref"].tolist(), sub["pred"].tolist()
        wer_raw, cer_raw = wer_cer(refs, hyps)
        wer_n, cer_n = wer_cer([normalize(r) for r in refs], [normalize(h) for h in hyps])
        summaries.append({"slice": sl, "n": len(sub),
                          "wer_raw": wer_raw, "cer_raw": cer_raw,
                          "wer_norm": wer_n, "cer_norm": cer_n})

    meta = {"model": args.model, "checkpoint": args.checkpoint, "protocol": "adapter-forced",
            "normalizer": norm_ver, "batch_size": args.batch_size, "gpus": gpus,
            "elapsed_sec": round(elapsed, 1),
            "rtf": round(elapsed / total_audio, 4) if total_audio else None,
            "results": summaries}
    (out_dir / "summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    pd.DataFrame(summaries).to_csv(out_dir / "summary.csv", index=False)

    print(f"\n{'='*70}\n{'slice':<12}{'n':>6}{'WER':>9}{'CER':>9}{'WER_n':>9}{'CER_n':>9}")
    for s in summaries:
        print(f"{s['slice']:<12}{s['n']:>6}{s['wer_raw']:>9}{s['cer_raw']:>9}"
              f"{s['wer_norm']:>9}{s['cer_norm']:>9}")
    print(f"{'='*70}\n{len(df)} utts in {elapsed:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main()
