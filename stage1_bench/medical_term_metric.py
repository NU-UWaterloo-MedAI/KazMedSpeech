#!/usr/bin/env python
"""Medical-term error metric over bench predictions (med_test / med_dev slices).

Joins a bench run's preds_med_*.tsv (audio,ref,pred) to the medical manifests via the
clip filename (e.g. test_000123.flac), pulls `medical_notations`
(comma-separated surface-form terms, in order of appearance), and computes:

  * term_recall / term_error_rate  — PRIMARY: for each reference term occurrence,
    does the normalized term phrase appear in the normalized hypothesis?
    (multi-word terms matched as token phrases; multiplicity respected)
  * entity_token_wer               — SECONDARY: jiwer word alignment; S+D rate over
    the reference token positions covered by term spans.

Noise guard: annotated terms that do NOT occur (normalized) in their own reference
are excluded and counted as `extraction_noise` — models are never penalized for
annotator paraphrases. Caveat (documented, applies equally to all systems): surface-form
matching, no lemmatization — correct stem with a different suffix counts as a miss.

Usage:
  python medical_term_metric.py                          # all results/* dirs with med preds
  python medical_term_metric.py results/<run_dir> ...    # specific runs
Outputs per run dir: term_metric.json + missed_terms_<slice>.csv; prints a summary table.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from collections import Counter
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]                    # repository root (code)
ROOT = Path(os.environ.get("KAZMEDSPEECH_ROOT", REPO))        # data, checkpoints and results
RESULTS_ROOT = ROOT / "stage1_bench" / "results"
MANIFESTS = {
    "med_test": ROOT / "data" / "medical" / "manifests" / "test.jsonl",
    "med_dev": ROOT / "data" / "medical" / "manifests" / "dev.jsonl",
    "tts_test_matched": ROOT / "data" / "tts" / "manifests" / "test_matched.jsonl",
    "tts_test_unseen": ROOT / "data" / "tts" / "manifests" / "test_unseen_speakers.jsonl",
}


def load_normalizer():
    spec = importlib.util.spec_from_file_location("kk_normalize", REPO / "eval" / "normalize.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.normalize_kk, mod.NORMALIZER_VERSION


NORM, NORM_VER = load_normalizer()


def load_manifest_terms(slice_name):
    """{clip_basename: (norm_ref_from_manifest, [norm_term, ...])}"""
    out = {}
    for line in MANIFESTS[slice_name].read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        s = json.loads(line)["source"]
        base = Path(s["audio_local_path"]).name
        terms = [NORM(t) for t in (s.get("medical_notations") or "").split(",")]
        terms = [t for t in terms if t]
        out[base] = terms
    return out


def find_spans(ref_tokens, term_tokens):
    """All start indices where term_tokens occurs as a subsequence window in ref_tokens."""
    n, m = len(ref_tokens), len(term_tokens)
    return [i for i in range(n - m + 1) if ref_tokens[i:i + m] == term_tokens]


def count_phrase(tokens, phrase_tokens):
    return len(find_spans(tokens, phrase_tokens))


def score_run(run_dir: Path, slices):
    import jiwer
    results = {}
    for sl in slices:
        preds_file = run_dir / f"preds_{sl}.tsv"
        if not preds_file.exists():
            continue
        df = pd.read_csv(preds_file, sep="\t", dtype=str, keep_default_na=False)
        terms_by_clip = load_manifest_terms(sl)

        occ_total = occ_hit = noise = 0
        ent_tok_total = ent_tok_err = 0
        clips_with_terms = 0
        missed = Counter()
        seen_terms = Counter()

        for _, row in df.iterrows():
            terms = terms_by_clip.get(row["audio"])
            if terms is None or not terms:
                continue
            # annotations list a term once per mention ("repeats kept"); count_phrase below
            # already counts every occurrence, so each distinct term must be scored once
            # (iterating over the listing would count a twice-said term 2x2 times)
            terms = list(dict.fromkeys(terms))
            ref_n, hyp_n = NORM(row["ref"]), NORM(row["pred"])
            ref_toks, hyp_toks = ref_n.split(), hyp_n.split()
            clip_counted = False

            # --- alignment for entity-token WER (once per clip) ---
            align = jiwer.process_words(ref_n, hyp_n).alignments[0] if ref_n and hyp_n else []
            # error flags per reference token position
            ref_err = [False] * len(ref_toks)
            for ch in align:
                if ch.type in ("substitute", "delete"):
                    for i in range(ch.ref_start_idx, ch.ref_end_idx):
                        if i < len(ref_err):
                            ref_err[i] = True

            for term in terms:
                t_toks = term.split()
                n_ref = count_phrase(ref_toks, t_toks)
                if n_ref == 0:
                    noise += 1          # LLM term absent from its own reference
                    continue
                clip_counted = True
                seen_terms[term] += n_ref
                n_hyp = count_phrase(hyp_toks, t_toks)
                hits = min(n_ref, n_hyp)
                occ_total += n_ref
                occ_hit += hits
                if hits < n_ref:
                    missed[term] += n_ref - hits
                # entity-token WER over every ref occurrence span
                for start in find_spans(ref_toks, t_toks):
                    for i in range(start, start + len(t_toks)):
                        ent_tok_total += 1
                        if ref_err[i]:
                            ent_tok_err += 1
            if clip_counted:
                clips_with_terms += 1

        if occ_total == 0:
            continue
        res = {
            "n_clips_scored": clips_with_terms,
            "term_occurrences": occ_total,
            "term_recall": round(occ_hit / occ_total * 100, 2),
            "term_error_rate": round((1 - occ_hit / occ_total) * 100, 2),
            "entity_token_wer": round(ent_tok_err / ent_tok_total * 100, 2) if ent_tok_total else None,
            "extraction_noise_terms": noise,
            "unique_terms": len(seen_terms),
        }
        results[sl] = res
        pd.DataFrame(
            [(t, m, seen_terms[t]) for t, m in missed.most_common()],
            columns=["term", "missed", "occurrences"],
        ).to_csv(run_dir / f"missed_terms_{sl}.csv", index=False)
    if results:
        (run_dir / "term_metric.json").write_text(
            json.dumps({"normalizer": NORM_VER, "results": results}, ensure_ascii=False, indent=2))
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="*", help="bench result dirs (default: all with med preds)")
    ap.add_argument("--slices", nargs="+", default=["med_test", "med_dev"], choices=list(MANIFESTS))
    args = ap.parse_args()

    dirs = [Path(d) for d in args.run_dirs] if args.run_dirs else \
        sorted(p for p in RESULTS_ROOT.iterdir()
               if p.is_dir() and any((p / f"preds_{s}.tsv").exists() for s in args.slices))
    if not dirs:
        print("no run dirs with medical predictions found"); return

    hdr = f"{'run':<52}{'slice':<10}{'clips':>6}{'occ':>7}{'recall%':>9}{'TER%':>7}{'entWER%':>9}{'noise':>7}"
    print(hdr); print("-" * len(hdr))
    for d in dirs:
        res = score_run(d, args.slices)
        for sl, r in res.items():
            print(f"{d.name[:51]:<52}{sl:<10}{r['n_clips_scored']:>6}{r['term_occurrences']:>7}"
                  f"{r['term_recall']:>9}{r['term_error_rate']:>7}"
                  f"{str(r['entity_token_wer']):>9}{r['extraction_noise_terms']:>7}")


if __name__ == "__main__":
    main()
