#!/usr/bin/env python
"""Re-score every saved bench run on med_test / med_dev against another set of references.

No inference: reuses each run's preds_med_{test,dev}.tsv and swaps the reference text for the
one in data/medical/manifests/{test,dev}_<refs>.jsonl (built by scripts/build_consensus_refs.py
and scripts/build_adjudicated_refs.py). `--refs consensus` gives the references of the released
development and test splits, which the paper reports. Our predictions were made while the
manifests still held the pipeline transcriptions, hence this step. Manifests extracted from the
public release already carry the consensus references, so the benchmarks score against them
directly and this script is not needed there. Writes a mirror tree so original results stay intact
(<dir> = results_ref_<refs>, or results_adjudicated for --refs adj):

  stage1_bench/<dir>/<run>/preds_med_{test,dev}.tsv   (ref = new references)
  stage1_bench/<dir>/<run>/summary.{csv,json}         (same columns as bench)
  stage1_bench/<dir>/<run>/term_metric.json, missed_terms_*.csv
  stage1_bench/<dir>/rescored_summary.csv             (old vs new, all runs)

Scoring is identical to bench_fleurs.py: `evaluate` WER/CER, raw and shared-normalized,
empty references dropped, empty predictions kept. Term metric = medical_term_metric.score_run
with the term annotations of the new references. A self-check first re-scores the OLD references
and must reproduce each run's stored summary.csv.
"""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

import argparse
import os
REPO = Path(__file__).resolve().parents[1]                    # repository root (code)
ROOT = Path(os.environ.get("KAZMEDSPEECH_ROOT", REPO))        # data, checkpoints and results
MAN = ROOT / "data" / "medical" / "manifests"
_ap = argparse.ArgumentParser()
_ap.add_argument("--refs", default="adj", choices=["adj", "consensus", "mod1", "mod3", "mod4"],
                 help="reference version: adj (= moderator4), consensus of moderators 1/3/4, or one annotator")
_args = _ap.parse_args()
_DIR = {"adj": "results_adjudicated"}.get(_args.refs, f"results_ref_{_args.refs}")
RES, OUT = ROOT / "stage1_bench" / "results", ROOT / "stage1_bench" / _DIR
SLICES = {"med_test": MAN / f"test_{_args.refs}.jsonl", "med_dev": MAN / f"dev_{_args.refs}.jsonl"}
print(f"references: {_args.refs} -> {OUT.name}")
IDS = {  # results dir -> run ID
    "whisper-large-v3-turbo__auto": "W0", "omniASR_LLM_1B_v2__auto": "O0", "facebook_mms-1b-all__forced": "M0",
    "whisper_kk_phaseB_5e-7_fixed_v2_checkpoint-11340__auto": "W1", "O1_omniasr_stage1__auto": "O1",
    "mms_kaz_full_stage1_3ep__forced": "M1",
    "W2_whisper_base_medical_checkpoint-1140__auto": "W2", "W3_whisper_medical_pilot_checkpoint-798__auto": "W3",
    "O2_omniasr_base_medical__auto": "O2", "O3_omniasr_staged_medical__auto": "O3",
    "M2_mms_base_medical__forced": "M2", "M3_mms_staged_medical__forced": "M3",
    "W2c_whisper_base_medical_cleared_checkpoint-494__auto": "W2c",
    "W3c_whisper_staged_medical_cleared_checkpoint-416__auto": "W3c",
    "O2c_omniasr_base_medical_cleared__auto": "O2c", "O3c_omniasr_staged_medical_cleared__auto": "O3c",
    "M2c_mms_base_medical_cleared__forced": "M2c", "M3c_mms_staged_medical_cleared__forced": "M3c",
    "W2v2_whisper_base_medical_checkpoint-935__auto": "W2v2", "W3v2_whisper_staged_medical_checkpoint-550__auto": "W3v2",
    "M2v2_mms_base_medical__forced": "M2v2", "M3v2_mms_staged_medical__forced": "M3v2",
    "W2v3_whisper_base_medical_checkpoint-735__auto": "W2v3", "W3v3_whisper_staged_medical_checkpoint-686__auto": "W3v3",
    "W3_1v3_whisper_staged_medical_checkpoint-1380__auto": "W3_1v3",
    "O2v3_O2v3_omniasr_base_medical__auto": "O2v3", "O3v3_O3v3_omniasr_staged_medical__auto": "O3v3",
    "M2v3_mms_base_medical__forced": "M2v3", "M3v3_mms_staged_medical__forced": "M3v3",
}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


normalize = load(REPO / "eval" / "normalize.py", "kk_normalize").normalize_kk
mtm = load(REPO / "stage1_bench" / "medical_term_metric.py", "mtm")
import evaluate  # noqa: E402  (after module loads, as in bench_fleurs)
WER, CER = evaluate.load("wer"), evaluate.load("cer")


def score(refs, hyps):
    keep = [(r, h) for r, h in zip(refs, hyps) if str(r).strip()]
    refs, hyps = [k[0] for k in keep], [k[1] for k in keep]
    return (round(WER.compute(predictions=hyps, references=refs) * 100, 2),
            round(CER.compute(predictions=hyps, references=refs) * 100, 2), len(refs))


def full_score(refs, hyps):
    w, c, n = score(refs, hyps)
    wn, cn, _ = score([normalize(r) for r in refs], [normalize(h) for h in hyps])
    return {"n": n, "wer_raw": w, "cer_raw": c, "wer_norm": wn, "cer_norm": cn}


def main():
    adj = {sl: {Path(json.loads(l)["source"]["audio_local_path"]).name: json.loads(l)["source"]["text"]
                for l in open(p, encoding="utf-8")} for sl, p in SLICES.items()}
    runs = sorted(d for d in RES.iterdir() if d.is_dir() and (d / "preds_med_test.tsv").exists())
    mtm.MANIFESTS = dict(SLICES)            # term metric reads adjudicated term annotations
    table, worst = [], 0.0
    for d in runs:
        stored = {(r.get("lang") or r.get("slice")): r for r in csv.DictReader(open(d / "summary.csv"))}
        old_terms = json.load(open(d / "term_metric.json"))["results"] if (d / "term_metric.json").exists() else {}
        od = OUT / d.name
        od.mkdir(parents=True, exist_ok=True)
        summaries = []
        for sl in SLICES:
            f = d / f"preds_{sl}.tsv"
            if not f.exists():
                continue
            df = pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)
            keys = [Path(a).name for a in df["audio"]]
            missing = [k for k in keys if k not in adj[sl]]
            if missing:
                sys.exit(f"{d.name}/{sl}: {len(missing)} clips not in adjudicated manifest, e.g. {missing[:3]}")
            old = full_score(list(df["ref"]), list(df["pred"]))
            if sl in stored:                          # self-check against the stored bench summary
                worst = max(worst, abs(old["wer_norm"] - float(stored[sl]["wer_norm"])))
            df_new = df.copy()
            df_new["ref"] = [adj[sl][k] for k in keys]
            new = full_score(list(df_new["ref"]), list(df_new["pred"]))
            df_new[["audio", "ref", "pred"]].to_csv(od / f"preds_{sl}.tsv", sep="\t", index=False)
            summaries.append({"lang": sl, **new})
            table.append({"run": d.name, "id": IDS.get(d.name, ""), "slice": sl,
                          "wer_norm_old": old["wer_norm"], "wer_norm_adj": new["wer_norm"],
                          "cer_norm_old": old["cer_norm"], "cer_norm_adj": new["cer_norm"],
                          "wer_raw_old": old["wer_raw"], "wer_raw_adj": new["wer_raw"],
                          "ter_old": old_terms.get(sl, {}).get("term_error_rate"), "ter_adj": None,
                          "entwer_old": old_terms.get(sl, {}).get("entity_token_wer"), "entwer_adj": None})
        pd.DataFrame(summaries).to_csv(od / "summary.csv", index=False)
        (od / "summary.json").write_text(json.dumps({"references": _args.refs,
                                                     "source_run": str(d), "results": summaries},
                                                    ensure_ascii=False, indent=2))
        terms = mtm.score_run(od, list(SLICES))
        for row in table:
            if row["run"] == d.name and row["slice"] in terms:
                row["ter_adj"] = terms[row["slice"]]["term_error_rate"]
                row["entwer_adj"] = terms[row["slice"]]["entity_token_wer"]
        print(f"  {IDS.get(d.name, d.name):<7} med_test WER_n "
              f"{next(r['wer_norm_old'] for r in table if r['run']==d.name and r['slice']=='med_test'):6.2f} -> "
              f"{next(r['wer_norm_adj'] for r in table if r['run']==d.name and r['slice']=='med_test'):6.2f}", flush=True)
    pd.DataFrame(table).to_csv(OUT / "rescored_summary.csv", index=False)
    print(f"\nself-check: max |re-scored old-ref WER_n - stored WER_n| = {worst:.3f}")
    print(f"wrote {OUT / 'rescored_summary.csv'} ({len(runs)} runs)")


if __name__ == "__main__":
    main()
