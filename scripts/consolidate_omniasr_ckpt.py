#!/usr/bin/env python
"""Consolidate a fairseq2 FSDP-sharded OmniASR checkpoint into a single state dict.

Our recipes (fsdp v1, 8 ranks) save model/pp_00/tp_00/sdp_00..07.pt where
EVERY tensor is sharded along dim 0 (verified: 1280-dim bias -> 160 per shard x 8).
This concatenates each key across shards, validates every resulting shape against
the state dict of the released base model, and writes one consolidated .pt that
`model.load_state_dict(..., strict=True)` accepts (stage1_bench/bench_omniasr_fleurs.py
loads it with --checkpoint).

Replicated (unsharded) tensors are detected by shape-match-with-base + identical
content across shards, and taken from shard 0.

The base model is only read for its tensor shapes. It is taken from --base, else from
$OMNIASR_BASE_CKPT, else resolved through the fairseq2 asset store (card omniASR_LLM_1B_v2,
downloaded into $FAIRSEQ2_CACHE_DIR on first use).

Usage (omnilingual-asr environment):
  python consolidate_omniasr_ckpt.py \
      --ckpt-dir .../checkpoints/step_8000/model/pp_00/tp_00 \
      [--base .../omniASR-LLM-1B-v2.pt] \
      [--out .../step_8000/model/consolidated.pt]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

BASE_CARD = "omniASR_LLM_1B_v2"


def default_base():
    """Released base checkpoint: $OMNIASR_BASE_CKPT, else via the fairseq2 asset store."""
    if os.environ.get("OMNIASR_BASE_CKPT"):
        return os.environ["OMNIASR_BASE_CKPT"]
    import omnilingual_asr  # noqa: F401  (registers the model cards)
    from fairseq2.assets import get_asset_download_manager, get_asset_store
    uri = get_asset_store().retrieve_card(BASE_CARD).field("checkpoint").as_uri()
    return str(get_asset_download_manager().download_model(uri, BASE_CARD))


def load_state(path, mmap=False):
    sd = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    return sd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-dir", required=True, help=".../step_N/model/pp_00/tp_00")
    ap.add_argument("--base", default=None,
                    help="base model .pt for reference shapes (default: $OMNIASR_BASE_CKPT, "
                         "else the fairseq2 asset store)")
    ap.add_argument("--out", default=None, help="output path (default: <step_N>/model/consolidated.pt)")
    args = ap.parse_args()

    ckpt_dir = Path(args.ckpt_dir)
    shard_files = sorted(ckpt_dir.glob("sdp_*.pt"))
    if not shard_files:
        raise SystemExit(f"no sdp_*.pt shards in {ckpt_dir}")
    print(f"{len(shard_files)} shards in {ckpt_dir}")

    base_path = args.base or default_base()
    print(f"reference shapes from {base_path} (mmap)")
    base = load_state(base_path, mmap=True)
    base_shapes = {k: tuple(v.shape) for k, v in base.items() if torch.is_tensor(v)}
    del base

    shards = [load_state(f) for f in shard_files]
    keys = set(shards[0].keys())
    for i, s in enumerate(shards[1:], 1):
        if set(s.keys()) != keys:
            raise SystemExit(f"shard {i} key set differs from shard 0")
    missing = keys - set(base_shapes)
    extra = set(base_shapes) - keys
    if missing:
        raise SystemExit(f"{len(missing)} keys absent from base model, e.g. {sorted(missing)[:3]}")
    if extra:
        print(f"  note: base has {len(extra)} keys not in checkpoint (e.g. {sorted(extra)[:3]})")

    out_sd, n_cat, n_repl = {}, 0, 0
    for k in shards[0].keys():
        parts = [s[k] for s in shards]
        ref = base_shapes[k]
        if tuple(parts[0].shape) == ref and all(torch.equal(parts[0], p) for p in parts[1:]):
            out_sd[k] = parts[0]                     # replicated tensor
            n_repl += 1
            continue
        cat = torch.cat(parts, dim=0)
        if tuple(cat.shape) != ref:
            raise SystemExit(f"shape mismatch for {k}: cat {tuple(cat.shape)} vs base {ref}")
        out_sd[k] = cat
        n_cat += 1

    out = Path(args.out) if args.out else ckpt_dir.parent.parent / "consolidated.pt"
    torch.save(out_sd, out)
    print(f"OK: {n_cat} concatenated + {n_repl} replicated tensors, all shapes verified")
    print(f"-> {out} ({out.stat().st_size/1e9:.2f} GB)")


if __name__ == "__main__":
    main()
