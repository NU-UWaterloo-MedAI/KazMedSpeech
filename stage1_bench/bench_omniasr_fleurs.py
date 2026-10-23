#!/usr/bin/env python
"""OmniASR benchmark on the medscribe frozen eval — FLEURS kk/ru/en + KSC2 dev.

Purpose: decide the B-baseline for the OmniASR leg — is omniASR_LLM_1B_v2 already
Kazakh-competent out of the box (skip Stage-1 finetuning), or does it lag Whisper's
Stage-1 checkpoint? Scores with the SAME shared normalizer as bench_fleurs.py, so
numbers are directly comparable across all three models.

Slices:
  kk / ru / en  : FLEURS test TSVs (same as the Whisper bench)
  kk_ksc2dev    : dev_asr_kk_ksc2.json (in-domain KSC2 + code-switch; the slice that
                  actually settles the skip-Stage-1 question)

Speed: one worker process per visible GPU (--gpus to cap), duration-sorted batches
(autoregressive decode runs until the longest utt in a batch finishes — sorting cuts
the padding waste), and the pipeline's internal batch_size passed through.

Run in the OmniASR uv venv (omniasr/.venv — has omnilingual_asr installed):
  /scratch/rakhat_meiramov/asr_exploration/omniasr/.venv/bin/python bench_omniasr_fleurs.py \
      --model omniASR_LLM_1B_v2 --batch-size 16
  # 7B reference row: --model omniASR_LLM_7B_v2 --batch-size 2
CUDA_VISIBLE_DEVICES picks the GPUs (e.g. =0,2,3); all model cards are cached.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

FAIRSEQ2_CACHE = "/scratch/rakhat_meiramov/asr_exploration/omniasr/fairseq2_cache"
os.environ.setdefault("FAIRSEQ2_CACHE_DIR", FAIRSEQ2_CACHE)

REPO = Path(__file__).resolve().parents[1]                    # .../medscribe_asr
BENCH_ASSETS = Path("/scratch/rakhat_meiramov/whisper_collection/bench")
TEST_TSV_PATH = BENCH_ASSETS / "test_tsv"
BASE_AUDIO_PATH = BENCH_ASSETS / "test"
KSC2_DEV_JSON = Path("/data/rakhat_meiramov/Fixed_JSON_rebalanced/dev_asr_kk_ksc2.json")
KSC2_AUDIO_ROOT = Path("/scratch/rakhat_meiramov/asr")

MAX_AUDIO_S = 39.0     # OmniASR hard cap is 40 s

FLEURS_TSV = {"kk": "val_test_kaz_kaz.tsv", "ru": "val_test_rus_rus.tsv", "en": "val_test_eng_eng.tsv"}
MED_MANIFESTS = {
    "med_test": Path("/scratch/rakhat_meiramov/medscribe_asr/data/medical/manifests/test.jsonl"),
    "med_dev": Path("/scratch/rakhat_meiramov/medscribe_asr/data/medical/manifests/dev.jsonl"),
}
LANG_CODE = {"kk": "kaz_Cyrl", "ru": "rus_Cyrl", "en": "eng_Latn", "kk_ksc2dev": "kaz_Cyrl",
             "med_test": "kaz_Cyrl", "med_dev": "kaz_Cyrl"}


def load_normalizer():
    spec = importlib.util.spec_from_file_location("kk_normalize", REPO / "eval" / "normalize.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.normalize_kk, mod.NORMALIZER_VERSION


def wer_cer(refs, hyps):
    # jiwer directly: this venv can't import `evaluate` (broken torchvision), and
    # evaluate's wer metric wraps jiwer anyway — identical numbers (verified).
    import jiwer
    wer = jiwer.wer(refs, hyps) * 100
    cer = jiwer.cer(refs, hyps) * 100
    return round(wer, 2), round(cer, 2)


def collect_slice(name, limit=0):
    """[(audio_path, ref)] for one eval slice."""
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


def run_shard(model_card, items, batch_size, use_lang, tag="", ckpt_path=None):
    """Transcribe [(slice, idx, path, ref, dur)] on the current process's GPU.
    Items are assumed duration-sorted; batches are cut consecutively."""
    from tqdm import tqdm
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

    if ckpt_path:
        # finetuned checkpoint: base card architecture + consolidated state dict
        # (same flow as asr_exploration/benchmark/bench_omniasr_finetuned.py)
        import torch
        from fairseq2.models.hub import load_model
        from fairseq2.data.tokenizers.hub import load_tokenizer
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        model = load_model(model_card, device=device, dtype=dtype)
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True)
        tokenizer = load_tokenizer(model_card)
        pipeline = ASRInferencePipeline(model_card=None, model=model,
                                        tokenizer=tokenizer, device=device, dtype=dtype)
    else:
        pipeline = ASRInferencePipeline(model_card=model_card)
    out = []
    # group by slice so lang conditioning stays uniform per call
    by_slice = {}
    for it in items:
        by_slice.setdefault(it[0], []).append(it)
    for sl, group in by_slice.items():
        for i in tqdm(range(0, len(group), batch_size), desc=f"{tag}{sl}", leave=True):
            chunk = group[i:i + batch_size]
            paths = [c[2] for c in chunk]
            if use_lang:
                hyps = pipeline.transcribe(paths, lang=[LANG_CODE[sl]] * len(paths),
                                           batch_size=len(paths))
            else:
                hyps = pipeline.transcribe(paths, batch_size=len(paths))
            out.extend((c[0], c[1], os.path.basename(c[2]), c[3], (h or "").strip())
                       for c, h in zip(chunk, hyps))
    return out


def _worker(rank, physical_gpu, model_card, items, batch_size, use_lang, tmp_dir, ckpt_path):
    # must run before torch/fairseq2 import in this process
    os.environ["CUDA_VISIBLE_DEVICES"] = physical_gpu
    os.environ["FAIRSEQ2_CACHE_DIR"] = FAIRSEQ2_CACHE
    import pandas as pd
    rows = run_shard(model_card, items, batch_size, use_lang,
                     tag=f"gpu{physical_gpu}:", ckpt_path=ckpt_path)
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
    ap.add_argument("--model", default="omniASR_LLM_1B_v2", help="fairseq2 model card")
    ap.add_argument("--checkpoint", default=None,
                    help="consolidated finetuned state dict (.pt) to load over the base card "
                         "(see scripts/consolidate_omniasr_ckpt.py)")
    ap.add_argument("--tag", default=None,
                    help="results dir name override (auto tag collides when two runs share "
                         "a best step number, e.g. O2/O3 both step_700)")
    ap.add_argument("--slices", nargs="+", default=["kk", "ru", "en", "kk_ksc2dev"],
                    choices=["kk", "ru", "en", "kk_ksc2dev", "med_test", "med_dev"])
    ap.add_argument("--batch-size", type=int, default=16, help="use 1-2 for the 7B LLM")
    ap.add_argument("--gpus", type=int, default=0, help="max GPUs to use (0 = all visible)")
    ap.add_argument("--no-lang", action="store_true",
                    help="skip language conditioning (auto for CTC model cards)")
    ap.add_argument("--limit", type=int, default=0, help="cap utts per slice (smoke test)")
    ap.add_argument("--out", default=str(REPO / "stage1_bench" / "results"))
    args = ap.parse_args()

    import pandas as pd
    import soundfile as sf

    normalize, norm_ver = load_normalizer()
    use_lang = not args.no_lang and "CTC" not in args.model.upper()
    gpus = visible_gpus()
    if args.gpus:
        gpus = gpus[:args.gpus]
    print(f"model={args.model} batch={args.batch_size} gpus={gpus or 'CPU'} "
          f"lang_conditioning={use_lang} normalizer={norm_ver}")

    # collect + duration-filter + duration-sort all slices up front
    items, skipped = [], {}
    for sl in args.slices:
        n_long = 0
        for idx, (p, ref) in enumerate(collect_slice(sl, args.limit)):
            d = sf.info(p).duration
            if d <= MAX_AUDIO_S:
                items.append((sl, idx, p, ref, d))
            else:
                n_long += 1
        skipped[sl] = n_long
        print(f"  {sl}: {sum(1 for i in items if i[0]==sl)} utts ({n_long} skipped >{MAX_AUDIO_S}s)")
    if not items:
        print("No test items found."); return
    items.sort(key=lambda it: it[4])            # duration-sorted
    total_audio = sum(it[4] for it in items)

    t0 = time.time()
    if len(gpus) > 1:
        import multiprocessing as mp
        import tempfile
        with tempfile.TemporaryDirectory(prefix="bench_omniasr_") as tmp_dir:
            # stride over the duration-sorted list: balanced AND internally sorted shards
            shards = [items[r::len(gpus)] for r in range(len(gpus))]
            ctx = mp.get_context("spawn")
            procs = []
            for r, g in enumerate(gpus):
                p = ctx.Process(target=_worker, args=(
                    r, g, args.model, shards[r], args.batch_size, use_lang, tmp_dir,
                    args.checkpoint))
                p.start(); procs.append(p)
            for p in procs:
                p.join()
            if any(p.exitcode != 0 for p in procs):
                raise RuntimeError(f"worker exit codes: {[p.exitcode for p in procs]}")
            df = pd.concat([pd.read_parquet(f) for f in sorted(Path(tmp_dir).glob("shard_*.parquet"))])
    else:
        rows = run_shard(args.model, items, args.batch_size, use_lang,
                         ckpt_path=args.checkpoint)
        df = pd.DataFrame(rows, columns=["slice", "idx", "audio", "ref", "pred"])
    elapsed = time.time() - t0

    df = df.sort_values(["slice", "idx"])
    # tag: model [+ finetune step] + decode mode; runs must not overwrite each other
    tag = args.tag or args.model
    if args.checkpoint and not args.tag:
        step = next((p for p in Path(args.checkpoint).parts if p.startswith("step_")), "ft")
        tag = f"{args.model}_ft-{step}"
    out_dir = Path(args.out) / f"{tag}__{'forced' if use_lang else 'auto'}"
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
        summaries.append({"slice": sl, "n": len(sub), "skipped_long": skipped.get(sl, 0),
                          "wer_raw": wer_raw, "cer_raw": cer_raw,
                          "wer_norm": wer_n, "cer_norm": cer_n})

    meta = {"model": args.model, "checkpoint": args.checkpoint,
            "lang_conditioning": use_lang, "normalizer": norm_ver,
            "batch_size": args.batch_size, "gpus": gpus, "elapsed_sec": round(elapsed, 1),
            "rtf": round(elapsed / total_audio, 4) if total_audio else None,
            "utts_per_sec": round(len(df) / elapsed, 2), "results": summaries}
    (out_dir / "summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    pd.DataFrame(summaries).to_csv(out_dir / "summary.csv", index=False)

    print(f"\n{'='*70}\n{'slice':<12}{'n':>6}{'WER':>9}{'CER':>9}{'WER_n':>9}{'CER_n':>9}")
    for s in summaries:
        print(f"{s['slice']:<12}{s['n']:>6}{s['wer_raw']:>9}{s['cer_raw']:>9}"
              f"{s['wer_norm']:>9}{s['cer_norm']:>9}")
    print(f"{'='*70}\n{len(df)} utts in {elapsed:.0f}s "
          f"({len(df)/elapsed:.1f} utt/s on {len(gpus) or 'CPU'} gpu(s)) -> {out_dir}")


if __name__ == "__main__":
    main()
