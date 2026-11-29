#!/usr/bin/env python
"""Build dev/test manifests whose references are the adjudicated (moderator4) annotations.

Input : human_validated_transcriptions/medical-speech-dataset annotation.xlsx, sheet
        'moderator4' (the native-speaker adjudicator). Read with the stdlib (an .xlsx is
        zipped XML), so no openpyxl is needed.
Output: data/medical/manifests/{dev,test}_adj.jsonl — same audio_local_path and order as
        {dev,test}.jsonl; `text`, `medical_notations`, `medical_domain`, `dominant_language`,
        `is_code_switched_russian` taken from the adjudicator; the pipeline text is kept as
        `text_pipeline`.
Join  : (split, idx) -> our clip {split}_{idx:06d}.flac, verified by checking that the sheet's
        `orig_transcription` (the tool's starting text) equals our manifest text.

The annotation workbook (one sheet per annotator) is not part of the public release, and the
released development and test splits already carry the consensus references. This script and
build_consensus_refs.py document how those references were derived.
"""
import json
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]                    # repository root (code)
ROOT = Path(os.environ.get("KAZMEDSPEECH_ROOT", REPO))        # data, checkpoints and results
XLSX = ROOT / "human_validated_transcriptions" / "medical-speech-dataset annotation.xlsx"
MAN = ROOT / "data" / "medical" / "manifests"
SHEET = "moderator4"
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def read_sheet(path, name):
    z = zipfile.ZipFile(path)
    shared = ["".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t"))
              for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS)]
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rmap = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    sheet = next(s for s in wb.find("m:sheets", NS) if s.get("name") == name)
    root = ET.fromstring(z.read("xl/" + rmap[sheet.get(f"{{{NS['r']}}}id")].replace("xl/", "").lstrip("/")))
    rows = []
    for row in root.find("m:sheetData", NS).findall("m:row", NS):
        d = {}
        for c in row.findall("m:c", NS):
            v, t = c.find("m:v", NS), c.get("t")
            if t == "s" and v is not None:
                val = shared[int(v.text)]
            elif t == "inlineStr":
                val = "".join(x.text or "" for x in c.iter(f"{{{NS['m']}}}t"))
            else:
                val = v.text if v is not None else ""
            d[re.match(r"[A-Z]+", c.get("r")).group()] = val
        rows.append(d)
    header = rows[0]
    return [{header[k]: v for k, v in r.items() if k in header} for r in rows[1:]]


def as_bool(x):
    return str(x).strip().lower() in ("1", "1.0", "true")


def main():
    rows = [r for r in read_sheet(XLSX, SHEET) if r.get("split") in ("dev", "test")]
    by_key = {(r["split"], int(float(r["idx"]))): r for r in rows}
    print(f"{SHEET}: {len(rows)} dev/test rows, done={sum(as_bool(r.get('done')) for r in rows)}")
    ok = True
    for split in ["dev", "test"]:
        src = [json.loads(l)["source"] for l in open(MAN / f"{split}.jsonl", encoding="utf-8")]
        out, mism, missing, changed = [], 0, 0, 0
        for s in src:
            idx = int(Path(s["audio_local_path"]).stem.split("_")[-1])
            r = by_key.get((split, idx))
            if r is None or not as_bool(r.get("done")):
                missing += 1
                continue
            if (r.get("orig_transcription") or "").strip() != (s["text"] or "").strip():
                mism += 1
            s2 = dict(s)
            s2["text_pipeline"] = s["text"]
            s2["text"] = r["transcription"]
            s2["medical_notations"] = r.get("medical_notations") or ""
            s2["medical_domain"] = r.get("medical_domain") or ""
            s2["dominant_language"] = r.get("dominant_language") or ""
            s2["is_code_switched_russian"] = as_bool(r.get("is_code_switched_russian"))
            changed += s2["text"].strip() != s["text"].strip()
            out.append({"source": s2})
        print(f"{split}: {len(src)} clips | joined {len(out)} | missing/undone {missing} | "
              f"orig_transcription != our text: {mism} | adjudicated text differs from pipeline: {changed}")
        if missing or mism:
            ok = False
            continue
        with open(MAN / f"{split}_adj.jsonl", "w", encoding="utf-8") as f:
            for o in out:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
        print(f"   -> {MAN / f'{split}_adj.jsonl'}")
    if not ok:
        print("NOT WRITTEN for splits with missing rows or join mismatches — join needs fixing")
        sys.exit(1)


if __name__ == "__main__":
    main()
