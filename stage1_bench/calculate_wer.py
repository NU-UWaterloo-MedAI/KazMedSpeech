#!/usr/bin/env python
"""Standalone WER/CER re-scorer for stage1_bench prediction files — kk / ru / en.

  * reads the `preds_{lang}.tsv` files that bench_fleurs.py saves under
    stage1_bench/results/<checkpoint_tag>/ (columns: audio, ref, pred),
  * normalized mode uses the SHARED normalizer (eval/normalize.py), so re-scored
    numbers match bench_fleurs.py and the cross-model comparison exactly,
  * can score several checkpoint result dirs at once -> side-by-side table
    (re-score without re-running GPU inference).

Raw mode = texts exactly as saved (case + punctuation).
Rows with an empty reference are dropped; empty PREDICTIONS are kept and count
as deletions (dropping them would hide failed transcriptions).

Usage:
  python calculate_wer.py                                  # all dirs under results/
  python calculate_wer.py results/checkpoint-8000          # one run
  python calculate_wer.py results/a results/b --langs kk   # compare two, kk only
  python calculate_wer.py --langs med_test med_dev         # KazMedSpeech splits
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]                    # repository root (code)
ROOT = Path(os.environ.get("KAZMEDSPEECH_ROOT", REPO))        # data, checkpoints and results
RESULTS_ROOT = ROOT / "stage1_bench" / "results"
LANGUAGES = ["kk", "ru", "en", "kk_ksc2dev"]
KAZMEDSPEECH = ["med_test", "med_dev", "tts_test_matched", "tts_test_unseen"]   # opt-in via --langs


def load_normalizer():
    spec = importlib.util.spec_from_file_location("kk_normalize", REPO / "eval" / "normalize.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.normalize_kk, mod.NORMALIZER_VERSION


class WERCalculator:
    """Recompute WER/CER (raw + shared-normalized) from saved prediction TSVs."""

    def __init__(self, languages=None):
        import evaluate
        self.languages = languages or LANGUAGES
        self.wer = evaluate.load("wer")
        self.cer = evaluate.load("cer")
        self.normalize, self.norm_ver = load_normalizer()
        print(f"WER calculator: langs={self.languages} normalizer={self.norm_ver}")

    def load_pairs(self, tsv: Path):
        """(refs, preds) from a bench_fleurs preds file; empty refs dropped, empty preds kept."""
        df = pd.read_csv(tsv, delimiter="\t", low_memory=False,
                         dtype=str, keep_default_na=False)
        if not {"ref", "pred"}.issubset(df.columns):
            print(f"  ! {tsv.name}: expected columns audio/ref/pred, got {list(df.columns)}")
            return [], []
        df = df[df["ref"].str.strip() != ""]
        return df["ref"].tolist(), df["pred"].tolist()

    def score(self, refs, preds):
        if not refs:
            return None
        return {
            "wer": round(self.wer.compute(predictions=preds, references=refs) * 100, 2),
            "cer": round(self.cer.compute(predictions=preds, references=refs) * 100, 2),
        }

    def evaluate_language(self, run_dir: Path, lang: str):
        tsv = run_dir / f"preds_{lang}.tsv"
        if not tsv.exists():
            return None
        refs, preds = self.load_pairs(tsv)
        if not refs:
            return None
        raw = self.score(refs, preds)
        norm = self.score([self.normalize(r) for r in refs],
                          [self.normalize(p) for p in preds])
        n_empty = sum(1 for p in preds if not p.strip())
        return {"lang": lang, "n": len(refs), "empty_preds": n_empty,
                "wer_raw": raw["wer"], "cer_raw": raw["cer"],
                "wer_norm": norm["wer"], "cer_norm": norm["cer"]}

    def evaluate_run(self, run_dir: Path):
        rows = [r for lang in self.languages if (r := self.evaluate_language(run_dir, lang))]
        for r in rows:
            r["run"] = run_dir.name
        return rows


def print_table(rows):
    hdr = f"{'run':<44}{'lang':<6}{'n':>6}{'empty':>7}{'WER':>8}{'CER':>8}{'WER_n':>8}{'CER_n':>8}"
    print("\n" + "=" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['run'][:43]:<44}{r['lang']:<6}{r['n']:>6}{r['empty_preds']:>7}"
              f"{r['wer_raw']:>8}{r['cer_raw']:>8}{r['wer_norm']:>8}{r['cer_norm']:>8}")
    print("=" * len(hdr))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="*",
                    help="results dirs containing preds_{lang}.tsv (default: every subdir of results/)")
    ap.add_argument("--langs", nargs="+", default=LANGUAGES, choices=LANGUAGES + KAZMEDSPEECH)
    ap.add_argument("--save", action="store_true",
                    help="also write rescored.csv/json into each run dir")
    args = ap.parse_args()

    if args.run_dirs:
        run_dirs = [Path(d) for d in args.run_dirs]
    else:
        run_dirs = sorted(p for p in RESULTS_ROOT.iterdir() if p.is_dir()) if RESULTS_ROOT.is_dir() else []
    run_dirs = [d for d in run_dirs if d.is_dir()]
    if not run_dirs:
        print(f"No run dirs found (looked in {RESULTS_ROOT}). Run bench_fleurs.py first.")
        return

    calc = WERCalculator(languages=args.langs)
    all_rows = []
    for d in run_dirs:
        rows = calc.evaluate_run(d)
        if not rows:
            print(f"  (no preds_*.tsv in {d})")
            continue
        all_rows.extend(rows)
        if args.save:
            pd.DataFrame(rows).to_csv(d / "rescored.csv", index=False)
            (d / "rescored.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))

    if all_rows:
        print_table(all_rows)


if __name__ == "__main__":
    main()
