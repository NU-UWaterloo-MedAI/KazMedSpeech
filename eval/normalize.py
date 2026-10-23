"""Shared Kazakh text normalizer for medscribe_asr.

ONE normalizer, used in two places so the cross-model comparison is fair:
  1. build_shared_corpus.py derives `text_norm` (training target for the
     normalized-space models: MMS-CTC, OmniASR-normalized).
  2. eval/ applies it to BOTH references and hypotheses before scoring WER/CER,
     so Whisper's rich orthography and MMS's bare charset are compared on equal
     footing.

Design: entity-safe. It lowercases and removes punctuation, but PRESERVES digits
and units (`50 мг` must survive) because the medical metric depends on them.
It does NOT spell out numbers — that keeps it simple and reversible; the existing
`dataset_kk_normalized` does expand digits, so exact agreement with it is not
expected (build_shared_corpus reports the gap as a sanity check).

Versioned: bump NORMALIZER_VERSION on any behavior change so frozen results stay
traceable.
"""
from __future__ import annotations
import re
import sys
import unicodedata

NORMALIZER_VERSION = "kk-v1"

# Anything that is not a Unicode word char (letters/digits/underscore) or space
# becomes a space, so punctuation acts as a token boundary ("АҚШ-тың" -> "ақш тың").
_NON_WORD = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WS = re.compile(r"\s+", flags=re.UNICODE)


def normalize_kk(text: str | None, keep_digits: bool = True) -> str:
    """Return the normalized form used for fair WER/CER scoring and norm targets."""
    if not text:
        return ""
    t = unicodedata.normalize("NFC", str(text))
    t = t.lower()
    t = _NON_WORD.sub(" ", t)   # drop punctuation/quotes/«»/dashes -> space
    t = t.replace("_", " ")     # \w keeps underscore; we don't want it
    if not keep_digits:
        t = re.sub(r"\d+", " ", t)
    t = _WS.sub(" ", t).strip()
    return t


if __name__ == "__main__":
    # Quick manual check:  echo "АҚШ-тың 50 мг." | python eval/normalize.py
    for line in sys.stdin:
        print(normalize_kk(line))
