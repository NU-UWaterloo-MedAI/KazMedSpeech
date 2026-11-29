#!/usr/bin/env python
"""Bootstrap confidence intervals of the ASR validation table (Table 6), and two charts of the same numbers.

Models: Kazakh baseline and corpus fine-tuned model for Whisper, OmniASR, MMS (RUNS below).
Metrics:
  a  medical test WER (normalised)
  b  medical-term error rate
  c  FLEURS Kazakh WER (normalised); not reported in the paper, computed only when every run
     has FLEURS predictions (preds_kk.tsv)
CIs: 2,000 bootstrap replicates; medical test clips resampled WITHIN each recording (same scheme
as the inter-annotator section), FLEURS utterances resampled freely. The same replicate indices
are used for every model, so baseline-vs-fine-tuned differences are paired. The recording of
each test clip comes from eval/eval_recordings.tsv (anonymous labels).

References: REFS=consensus (default) are those of the released test split and of the paper.
With a manifest extracted from the release, test.jsonl and stage1_bench/results/ are used as
they are. Our own predictions were re-scored by stage1_bench/rescore_adjudicated.py into
results_ref_<REFS>/ against test_<REFS>.jsonl, and those are used when present.

Writes next to this script: validation_stats_<REFS>.json (point estimates + CIs),
validation_bars.{pdf,png}, validation_change.{pdf,png}.
"""
import glob
import importlib.util
import json
import os
from pathlib import Path

import jiwer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]                    # repository root (code)
ROOT = Path(os.environ.get("KAZMEDSPEECH_ROOT", REPO))        # data, checkpoints and results
REFS = os.environ.get("REFS", "consensus")   # consensus | adj (= moderator4) | mod1 | mod3 | mod4
MAN = ROOT / "data" / "medical" / "manifests"
TEST_MANIFEST = MAN / f"test_{REFS}.jsonl" if (MAN / f"test_{REFS}.jsonl").exists() else MAN / "test.jsonl"
RES = ROOT / "stage1_bench" / "results"
ADJ = ROOT / "stage1_bench" / ("results_adjudicated" if REFS == "adj" else f"results_ref_{REFS}")
if not ADJ.exists():                    # medical predictions scored against the manifest directly
    ADJ = RES
OUT = Path(__file__).resolve().parent
B, SEED = 2000, 20261021
RUNS = {  # architecture -> (baseline dir, fine-tuned dir): the result directories of the paper's runs
    "Whisper": ("whisper_kk_phaseB_5e-7_fixed_v2_checkpoint-11340__auto",
                "W3v3_whisper_staged_medical_checkpoint-686__auto"),
    "OmniASR": ("O1_omniasr_stage1__auto", "O3v3_O3v3_omniasr_staged_medical__auto"),
    "MMS": ("mms_kaz_full_stage1_3ep__forced", "M3v3_mms_staged_medical__forced"),
}
ARCH_NOTE = {"Whisper": "encoder–decoder", "OmniASR": "LLM decoder", "MMS": "CTC"}

spec = importlib.util.spec_from_file_location("n", REPO / "eval" / "normalize.py")
nm = importlib.util.module_from_spec(spec); spec.loader.exec_module(nm)
NORM = nm.normalize_kk


def per_utt_errors(refs, hyps):
    """(errors, ref_words) per utterance, normalised text; matches corpus-level jiwer WER."""
    refs = [NORM(r) for r in refs]
    hyps = [NORM(h) for h in hyps]
    errs, lens = [], []
    for r, h in zip(refs, hyps):
        n = len(r.split())
        if n == 0:                       # bench drops empty references
            errs.append(0); lens.append(0); continue
        if not h.split():
            errs.append(n); lens.append(n); continue
        o = jiwer.process_words(r, h)
        errs.append(o.substitutions + o.deletions + o.insertions); lens.append(n)
    return np.array(errs, float), np.array(lens, float)


def per_clip_terms(refs, hyps, notations):
    """(hits, occurrences) per clip — same rules as medical_term_metric.py."""
    hits, occ = [], []
    for r, h, notes in zip(refs, hyps, notations):
        rt, ht = NORM(r).split(), NORM(h).split()
        hi = oc = 0
        for t in dict.fromkeys(NORM(x) for x in (notes or "").split(",")):   # distinct terms
            tt = t.split()
            if not tt:
                continue
            nr = sum(rt[i:i + len(tt)] == tt for i in range(len(rt) - len(tt) + 1))
            if nr == 0:                  # term absent from its own reference: excluded as noise
                continue
            nh = sum(ht[i:i + len(tt)] == tt for i in range(len(ht) - len(tt) + 1))
            oc += nr; hi += min(nr, nh)
        hits.append(hi); occ.append(oc)
    return np.array(hits, float), np.array(occ, float)


def load_preds(path, order):
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    df.index = [Path(a).name for a in df["audio"]]
    return df.loc[order]


def main():
    test = [json.loads(l)["source"] for l in open(TEST_MANIFEST, encoding="utf-8")]
    order = [Path(s["audio_local_path"]).name for s in test]
    rec_of = pd.read_csv(REPO / "eval" / "eval_recordings.tsv", sep="\t", dtype=str).set_index("clip")["recording"]
    recording = np.array([rec_of[Path(a).stem] for a in order])
    notes = [s.get("medical_notations", "") for s in test]

    # per-clip arrays for every run. FLEURS: utterance set shared by an architecture's two runs
    # (OmniASR benches score 1,218 of the 1,225 utterances), so pairing is within architecture.
    def read_fleurs(d):
        fl = pd.read_csv(RES / d / "preds_kk.tsv", sep="\t", dtype=str, keep_default_na=False)
        fl.index = [Path(a).name for a in fl["audio"]]
        assert fl.index.is_unique, d
        return fl
    have_fleurs = all((RES / d / "preds_kk.tsv").exists() for dirs in RUNS.values() for d in dirs)
    stats, fleurs_n = {}, {}
    for arch, (b_dir, f_dir) in RUNS.items():
        flb = flf = None
        if have_fleurs:
            flb, flf = read_fleurs(b_dir), read_fleurs(f_dir)
            common = [u for u in flb.index if u in set(flf.index)]
            fleurs_n[arch] = len(common)
        for role, d, fl in (("baseline", b_dir, flb), ("finetuned", f_dir, flf)):
            med = load_preds(ADJ / d / "preds_med_test.tsv", order)
            e, n = per_utt_errors(med["ref"], med["pred"])
            th, to = per_clip_terms(med["ref"], med["pred"], notes)
            stats[(arch, role)] = dict(e=e, n=n, th=th, to=to)
            if have_fleurs:
                fl = fl.loc[common]
                fe, fn = per_utt_errors(fl["ref"], fl["pred"])
                stats[(arch, role)].update(fe=fe, fn=fn)
    if have_fleurs:
        print("FLEURS utterances per architecture:", fleurs_n)
    else:
        print("no FLEURS predictions (preds_kk.tsv) for every run: metric c is skipped")

    # bootstrap indices: within-recording for the medical test, plain for FLEURS
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(recording == r) for r in np.unique(recording)]
    med_idx = np.stack([np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
                        for _ in range(B)])
    fl_idx = {a: rng.integers(0, nf, size=(B, nf)) for a, nf in fleurs_n.items()}

    def metric(s, which, idx=None):
        if which == "wer":
            e, n = (s["e"], s["n"]) if idx is None else (s["e"][idx].sum(1), s["n"][idx].sum(1))
            return 100 * (e.sum() / n.sum() if idx is None else e / n)
        if which == "ter":
            h, o = (s["th"], s["to"]) if idx is None else (s["th"][idx].sum(1), s["to"][idx].sum(1))
            return 100 * (1 - (h.sum() / o.sum() if idx is None else h / o))
        if which == "fleurs":
            e, n = (s["fe"], s["fn"]) if idx is None else (s["fe"][idx].sum(1), s["fn"][idx].sum(1))
            return 100 * (e.sum() / n.sum() if idx is None else e / n)

    out = {}
    for arch in RUNS:
        for which, idx in [("wer", med_idx), ("ter", med_idx)] + ([("fleurs", fl_idx[arch])] if have_fleurs else []):
            sb, sf = stats[(arch, "baseline")], stats[(arch, "finetuned")]
            pb, pf = metric(sb, which), metric(sf, which)
            bb, bf = metric(sb, which, idx), metric(sf, which, idx)
            rel = 100 * (bf - bb) / bb
            out.setdefault(arch, {})[which] = {
                "baseline": pb, "baseline_ci": np.percentile(bb, [2.5, 97.5]).tolist(),
                "finetuned": pf, "finetuned_ci": np.percentile(bf, [2.5, 97.5]).tolist(),
                "rel_change": 100 * (pf - pb) / pb, "rel_change_ci": np.percentile(rel, [2.5, 97.5]).tolist(),
                "abs_change": pf - pb, "abs_change_ci": np.percentile(bf - bb, [2.5, 97.5]).tolist(),
            }
    json.dump(out, open(OUT / f"validation_stats_{REFS}.json", "w"), indent=2)

    print(f"{'':9}{'metric':<8}{'baseline [95% CI]':>24}{'fine-tuned [95% CI]':>24}{'rel. change [95% CI]':>26}")
    for arch, d in out.items():
        for which, v in d.items():
            print(f"{arch:<9}{which:<8}{v['baseline']:8.2f} [{v['baseline_ci'][0]:5.2f},{v['baseline_ci'][1]:6.2f}]"
                  f"{v['finetuned']:8.2f} [{v['finetuned_ci'][0]:5.2f},{v['finetuned_ci'][1]:6.2f}]"
                  f"{v['rel_change']:+8.1f}% [{v['rel_change_ci'][0]:+5.1f},{v['rel_change_ci'][1]:+5.1f}]")
    draw(out)


def draw(out):
    for f in glob.glob("/usr/share/fonts/liberation-sans/*.ttf"):
        fm.fontManager.addfont(f)
    INK, MUT, GRID = "#26251f", "#6e6c64", "#e3e1dc"
    import sys
    LIGHT = sys.argv[1] if len(sys.argv) > 1 else "#86b6ef"
    SUFFIX = sys.argv[2] if len(sys.argv) > 2 else ""
    DARK = "#1c5cab"
    plt.rcParams.update({
        "font.family": "Liberation Sans", "font.size": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    })
    archs = list(out)
    panels = [("wer", "Medical test WER (%)"), ("ter", "Medical-term error rate (%)"),
              ("fleurs", "FLEURS Kazakh WER (%)")]
    panels = [p for p in panels if p[0] in out[archs[0]]]
    W = 183 / 25.4 * len(panels) / 3          # double-column width (in) for three panels

    # ---- A: bars with marginal CIs ----
    fig, axes = plt.subplots(1, len(panels), figsize=(W, 2.15), gridspec_kw={"wspace": 0.38})
    x = np.arange(len(archs)); w = 0.36
    for k, (ax, (m, title)) in enumerate(zip(axes, panels)):
        for j, (role, col, off) in enumerate((("baseline", LIGHT, -w / 2 - 0.01), ("finetuned", DARK, w / 2 + 0.01))):
            vals = [out[a][m][role] for a in archs]
            lo = [out[a][m][role] - out[a][m][f"{role}_ci"][0] for a in archs]
            hi = [out[a][m][f"{role}_ci"][1] - out[a][m][role] for a in archs]
            ax.bar(x + off, vals, w, color=col, edgecolor="none", zorder=2,
                   label=["Kazakh baseline", "Fine-tuned on corpus"][j])
            ax.errorbar(x + off, vals, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.7,
                        capsize=1.8, capthick=0.7, zorder=3)
        ax.set_xticks(x); ax.set_xticklabels(archs)
        ax.tick_params(axis="x", length=0, pad=3)
        ax.set_ylabel(title)
        ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.set_ylim(0, None)
        ax.text(-0.22, 1.04, "abc"[k], transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=False,
               handlelength=1.0, handleheight=0.8, columnspacing=1.6)
    fig.savefig(OUT / f"validation_bars{SUFFIX}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"validation_bars{SUFFIX}.png", bbox_inches="tight")
    plt.close(fig)

    # ---- B: relative change with paired CIs ----
    fig, axes = plt.subplots(1, len(panels), figsize=(W, 1.75), sharey=True, gridspec_kw={"wspace": 0.12})
    y = np.arange(len(archs))[::-1]
    titles = ["Medical test WER", "Medical-term error rate", "FLEURS Kazakh WER"]
    for k, (ax, (m, _), t) in enumerate(zip(axes, panels, titles)):
        v = [out[a][m]["rel_change"] for a in archs]
        lo = [out[a][m]["rel_change"] - out[a][m]["rel_change_ci"][0] for a in archs]
        hi = [out[a][m]["rel_change_ci"][1] - out[a][m]["rel_change"] for a in archs]
        ax.axvline(0, color=MUT, lw=0.6, zorder=1)
        ax.errorbar(v, y, xerr=[lo, hi], fmt="o", color=DARK, ms=4, mec="white", mew=0.6,
                    elinewidth=0.9, capsize=2, capthick=0.9, zorder=3)
        ax.set_xlim(-30, 30)
        ax.set_xticks([-20, -10, 0, 10, 20])
        ax.set_xticklabels(["−20", "−10", "0", "+10", "+20"])
        ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.set_title(t, fontsize=7, pad=4)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.text(-0.04 if k else -0.36, 1.06, "abc"[k], transform=ax.transAxes, fontsize=8, fontweight="bold")
    axes[0].set_yticks(y); axes[0].set_yticklabels([f"{a} ({ARCH_NOTE[a]})" for a in archs])
    axes[0].set_ylim(-0.6, len(archs) - 0.4)
    fig.text(0.5 + 0.06, -0.06, "Relative change after fine-tuning (%)", ha="center", va="top", fontsize=7)
    fig.savefig(OUT / "validation_change.pdf", bbox_inches="tight")
    fig.savefig(OUT / "validation_change.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote validation_bars and validation_change (pdf + png)")


if __name__ == "__main__":
    main()
