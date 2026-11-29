#!/usr/bin/env python
"""Consensus dev/test references from three independent annotations (moderators 1, 3, 4).

Rule (fixed before any model was scored against the result):
  transcription  per clip, the annotator whose normalised text has the smallest summed
                 character edit distance to the other two (the medoid). Two identical
                 versions therefore win as a majority. Remaining ties go to the annotator
                 whose raw text is shared by the most others, then to moderator4 (native
                 speaker).
  categorical    dominant_language, is_code_switched_russian: majority of three.
  medical_domain label kept if listed by >= 2 annotators (order of first listing).
  medical_notations
                 term kept if listed by >= 2 annotators AND present in the consensus
                 transcription (normalised token phrase); count = median of the three
                 annotators' counts; ordered by first appearance in the transcription.

Outputs (same format/order as {dev,test}.jsonl):
  data/medical/manifests/{dev,test}_consensus.jsonl   + `consensus_source` per clip
  data/medical/manifests/{dev,test}_mod{1,3,4}.jsonl  each annotator alone (robustness)
  data/medical/manifests/consensus_stats.json
"""
import importlib.util
import json
import os
import statistics
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein

REPO = Path(__file__).resolve().parents[1]                    # repository root (code)
ROOT = Path(os.environ.get("KAZMEDSPEECH_ROOT", REPO))        # data, checkpoints and results
MAN = ROOT / "data" / "medical" / "manifests"
ANN = ["moderator1", "moderator3", "moderator4"]
TIEBREAK = "moderator4"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


adj = load(REPO / "scripts" / "build_adjudicated_refs.py", "adj")
NORM = load(REPO / "eval" / "normalize.py", "nrm").normalize_kk


def as_bool(x):
    return str(x).strip().lower() in ("1", "1.0", "true")


def terms(s):
    return [t.strip() for t in (s or "").split(",") if t.strip()]


def count_phrase(text_norm, term_norm):
    tt, rt = term_norm.split(), text_norm.split()
    return sum(rt[i:i + len(tt)] == tt for i in range(len(rt) - len(tt) + 1)) if tt else 0


def main():
    sheets = {}
    for a in ANN:
        rows = [r for r in adj.read_sheet(adj.XLSX, a) if r.get("split") in ("dev", "test") and as_bool(r.get("done"))]
        sheets[a] = {(r["split"], int(float(r["idx"]))): r for r in rows}
        print(f"{a}: {len(sheets[a])} done dev/test clips")

    stats = {"clips": 0, "unanimous": 0, "majority_2_of_3": 0, "medoid_all_differ": 0,
             "tiebreak_used": 0, "source": Counter()}
    for split in ["dev", "test"]:
        src = [json.loads(l)["source"] for l in open(MAN / f"{split}.jsonl", encoding="utf-8")]
        out = {"consensus": [], **{a: [] for a in ANN}}
        for s in src:
            idx = int(Path(s["audio_local_path"]).stem.split("_")[-1])
            recs = {a: sheets[a][(split, idx)] for a in ANN}
            raw = {a: (recs[a].get("transcription") or "").strip() for a in ANN}
            nrm = {a: NORM(raw[a]) for a in ANN}
            dist = {a: sum(Levenshtein.distance(nrm[a], nrm[b]) for b in ANN if b != a) for a in ANN}
            best = min(dist.values())
            cand = [a for a in ANN if dist[a] == best]
            if len(set(nrm.values())) == 1:
                stats["unanimous"] += 1
            elif len(set(nrm.values())) == 2:
                stats["majority_2_of_3"] += 1
            else:
                stats["medoid_all_differ"] += 1
            if len(cand) > 1:
                share = {a: sum(raw[a] == raw[b] for b in ANN) for a in cand}
                top = max(share.values())
                cand = [a for a in cand if share[a] == top]
                if len(cand) > 1:
                    if len({raw[a] for a in cand}) > 1:
                        stats["tiebreak_used"] += 1
                    cand = [TIEBREAK] if TIEBREAK in cand else cand[:1]
            pick = cand[0]
            stats["source"][pick] += 1
            text = raw[pick]
            text_n = NORM(text)

            # categorical fields: majority of three
            def vote(field, cast=lambda x: x):
                return Counter(cast(recs[a].get(field)) for a in ANN).most_common(1)[0][0]
            dom_lang = vote("dominant_language", lambda x: (x or "").strip())
            cs = vote("is_code_switched_russian", as_bool)
            # medical_domain: labels listed by >= 2 annotators, order of first listing
            dom_lists = [terms(recs[a].get("medical_domain")) for a in ANN]
            dom_count = Counter(d for lst in dom_lists for d in set(lst))
            domains = list(dict.fromkeys(d for lst in dom_lists for d in lst if dom_count[d] >= 2))
            # medical_notations: >= 2 annotators, present in the consensus text, median count
            per = [Counter(NORM(t) for t in terms(recs[a].get("medical_notations"))) for a in ANN]
            surface = {}
            for a in ANN:
                for t in terms(recs[a].get("medical_notations")):
                    surface.setdefault(NORM(t), t)
            notes = []
            for tn, surf in surface.items():
                if sum(1 for c in per if c[tn] > 0) < 2 or count_phrase(text_n, tn) == 0:
                    continue
                k = int(statistics.median([c[tn] for c in per]))
                first = text_n.find(tn)
                notes.append((first, [surf] * max(k, 1)))
            notes = [t for _, ts in sorted(notes, key=lambda x: x[0]) for t in ts]

            base = dict(s)
            base["text_pipeline"] = s["text"]
            out["consensus"].append({**base, "text": text, "consensus_source": pick,
                                     "medical_notations": ", ".join(notes),
                                     "medical_domain": ", ".join(domains),
                                     "dominant_language": dom_lang, "is_code_switched_russian": cs})
            for a in ANN:
                r = recs[a]
                out[a].append({**base, "text": raw[a],
                               "medical_notations": r.get("medical_notations") or "",
                               "medical_domain": r.get("medical_domain") or "",
                               "dominant_language": (r.get("dominant_language") or "").strip(),
                               "is_code_switched_russian": as_bool(r.get("is_code_switched_russian"))})
            stats["clips"] += 1
        names = {"consensus": f"{split}_consensus.jsonl", "moderator1": f"{split}_mod1.jsonl",
                 "moderator3": f"{split}_mod3.jsonl", "moderator4": f"{split}_mod4.jsonl"}
        for k, fn in names.items():
            with open(MAN / fn, "w", encoding="utf-8") as f:
                for o in out[k]:
                    f.write(json.dumps({"source": o}, ensure_ascii=False) + "\n")
    stats["source"] = dict(stats["source"])
    (MAN / "consensus_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
