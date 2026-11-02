# KazMedSpeech: code

Code accompanying KazMedSpeech, a Kazakh medical speech corpus with Kazakh–Russian code-switching (paper in preparation for
*Scientific Data*). **Private draft.** Paths are currently set for our cluster
(`/scratch/rakhat_meiramov/...`) and will be made configurable before release.

Dataset: `NU-UWaterloo-MedAI/KazMedSpeech` on the Hugging Face Hub (private draft), with two subsets,
`recorded` and `synthetic`.

## What is here, by paper section

| paper section | code |
|---|---|
| Methods, Kazakh speech recognition model (Table 1) | `whisper/train_kk_stage1.py` (two-phase Kazakh fine-tuning; same trainer for the medical stage) |
| Methods, evaluation splits (consensus reference) | `scripts/build_consensus_refs.py`, `scripts/build_adjudicated_refs.py` |
| Methods, synthetic pharmaceutical speech | `scripts/extract_tts_dataset.py` (converts the TTS release for training) |
| Technical Validation, three ASR architectures | trainers: `whisper/`, `mms/train_kk_stage1_mms.py`, `omniasr/*.yaml` (+ `omniasr/fairseq2_cards/`); launch: `scripts/launch_medical_v3.sh`, `scripts/bench_medical_v3.sh` |
| Technical Validation, evaluation protocol | text normaliser `eval/normalize.py`; benchmarks `stage1_bench/bench_*.py`; re-scoring `stage1_bench/calculate_wer.py`, `stage1_bench/rescore_adjudicated.py` |
| Technical Validation, medical-term error rate | `stage1_bench/medical_term_metric.py` |
| Figures 1 and 3 (incl. bootstrap confidence intervals) | `paper/figures_draft/make_fig1_pipeline.py`, `paper/figures_draft/make_fig3_candidates.py` |
| Data preparation for training | `scripts/extract_medical_dataset.py`, `scripts/make_rehearsal_subsets.py`, `scripts/build_omniasr_*_dataset.py`, `scripts/consolidate_omniasr_ckpt.py` |
| Release packaging | `scripts/build_release_repo.py` |

Not yet included: the corpus-construction pipeline (download, document-level transcription, forced
alignment, second recognition pass and fusion, de-identification and metadata labelling).

## Environments

- Whisper and MMS training, all Hugging Face benchmarks, the term metric: Python 3.10,
  PyTorch 2.8.0, Transformers 4.48.0.
- OmniASR training and benchmark: omnilingual-asr 0.2.0, fairseq2 0.8.1, PyTorch 2.9.1
  (Python 3.12). The dataset and model asset cards in `omniasr/fairseq2_cards/` go into the
  package's `cards/` directories.
- Error rates: jiwer 4.0.0 (via Hugging Face evaluate 0.4.6 in the Hugging Face benchmarks).

## Reproducing the validation

```bash
scripts/launch_medical_v3.sh W3v3 && scripts/bench_medical_v3.sh W3v3     # Whisper; likewise O3v3, M3v3
REFS=consensus python stage1_bench/rescore_adjudicated.py --refs consensus  # score saved predictions
python stage1_bench/medical_term_metric.py <results_dir>                    # medical-term error rate
```

## License

To be decided before public release.
