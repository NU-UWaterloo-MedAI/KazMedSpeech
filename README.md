# KazMedSpeech: code

Code accompanying the Data Descriptor *An annotated speech corpus of Kazakh medical dialogue with
Kazakh–Russian code-switching*. It covers the fine-tuning and evaluation of the three speech
recognition systems used in the technical validation (Whisper, OmniASR and MMS), the medical-term
error rate, the consensus references of the evaluation splits and the packaging of the dataset.

The dataset is on the Hugging Face Hub at
[NU-UWaterloo-MedAI/KazMedSpeech](https://huggingface.co/datasets/NU-UWaterloo-MedAI/KazMedSpeech).
It has two subsets, `recorded` (138.4 h of television and podcast recordings) and `synthetic`
(34.3 h of synthetic speech covering drug names).

## Contents

| paper section | code |
|---|---|
| Methods, Kazakh speech recognition model (Table 1) | `whisper/train_kk_stage1.py` |
| Methods, annotation of the evaluation splits (consensus references) | `scripts/build_consensus_refs.py`, `scripts/build_adjudicated_refs.py` |
| Figure 1 (workflow diagram) | `paper/figures/make_fig1_pipeline.py` |
| Technical Validation, three speech recognition architectures | trainers `whisper/train_kk_stage1.py`, `mms/train_kk_stage1_mms.py`, `omniasr/*.yaml` with `omniasr/fairseq2_cards/`; launch scripts `scripts/launch_medical_v3.sh`, `scripts/bench_medical_v3.sh`, `scripts/overnight_v3.sh` |
| Technical Validation, evaluation protocol | text normaliser `eval/normalize.py`; benchmarks `stage1_bench/bench_fleurs.py` (Whisper), `stage1_bench/bench_omniasr_fleurs.py`, `stage1_bench/bench_mms_fleurs.py`; re-scoring `stage1_bench/calculate_wer.py`, `stage1_bench/rescore_adjudicated.py` |
| Technical Validation, medical-term error rate | `stage1_bench/medical_term_metric.py` |
| Table 6, bootstrap confidence intervals | `paper/figures/validation_bootstrap.py`, `eval/eval_recordings.tsv` |
| Technical Validation, synthetic subset | `scripts/extract_tts_dataset.py`, `scripts/make_tts_training_manifests.py`, run `W3_1v3` |
| Data preparation for training | `scripts/extract_medical_dataset.py`, `scripts/build_omniasr_medical_dataset.py`, `scripts/build_omniasr_stage1_dataset.py`, `scripts/make_rehearsal_subsets.py`, `scripts/consolidate_omniasr_ckpt.py` |
| Data Records, packaging of the release | `scripts/build_release_repo.py` |

The corpus-construction pipeline itself (download, document-level transcription, forced alignment,
second recognition pass and fusion, de-identification and metadata labelling) is described in the
paper and is not part of this repository.

## Environments

Two Python environments were used.

- **Whisper and MMS** (training, benchmarks, term metric, bootstrap): Python 3.10, PyTorch 2.8.0,
  Hugging Face Transformers 4.48.0, `evaluate` 0.4.6 with jiwer 4.0.0, plus `datasets`,
  `torchaudio`, `librosa`, `soundfile`, `pandas`, `pyarrow`, `wandb` and `matplotlib`.
- **OmniASR** (training, benchmark, parquet conversion, checkpoint consolidation): Python 3.12,
  [omnilingual-asr](https://github.com/facebookresearch/omnilingual-asr) 0.2.0, fairseq2 0.8.1,
  PyTorch 2.9.1. The training recipe runs from a checkout of omnilingual-asr, given as
  `OMNIASR_REPO`. If `soundfile` cannot find libsndfile in this environment, add the
  `_soundfile_data` directory of the environment's `site-packages` to `LD_LIBRARY_PATH`.

The trainers log to Weights & Biases. `WANDB_MODE=offline` runs them without an account.

All reported runs used one node with eight NVIDIA H100 (80 GB) GPUs. Every process holds one batch,
so the number of processes is part of each recipe (`NPROC`, default 8).

## Paths

Code is taken from this checkout. Data, checkpoints and results live under one root directory, which
defaults to the checkout and can be moved with `KAZMEDSPEECH_ROOT`.

| variable | default | meaning |
|---|---|---|
| `KAZMEDSPEECH_ROOT` | repository root | root of `data/`, `checkpoints/`, `final_checkpoints/`, `stage1_bench/results/` and `logs/` |
| `OMNIASR_REPO` | none | checkout of omnilingual-asr 0.2.0, required for the OmniASR runs |
| `PYTHON`, `TORCHRUN` | `python`, `torchrun` | interpreter and launcher of the Whisper and MMS environment |
| `PYTHON_OMNIASR`, `TORCHRUN_OMNIASR` | `python`, `torchrun` | the same for the OmniASR environment |
| `NPROC` | `8` | training processes, one per GPU |
| `TRAIN_JSONL`, `DEV_JSONL` | `data/medical/manifests/{train,dev}.jsonl` | manifests of the recorded subset used for fine-tuning and checkpoint selection |
| `SLICES` | `med_test med_dev kk ru en kk_ksc2dev` | test sets of `scripts/bench_medical_v3.sh` |
| `STAGE1_MANIFEST_DIR` | `data/stage1/manifests` | manifests of the corpora behind the Kazakh baselines: `train_asr_{kk,ru,en}.json`, `dev_asr_kk_ksc2.json` |
| `STAGE1_AUDIO_ROOT` | `data/stage1/audio` | directory under which relative audio paths of those manifests resolve |
| `BENCH_ASSETS` | `data/bench` | FLEURS test sets: `test_tsv/val_test_{kaz_kaz,rus_rus,eng_eng}.tsv` and audio under `test/` |
| `OMNIASR_STAGE1_SRC` | `data/omniasr_stage1_src/version=0` | the same corpora in the omnilingual-asr parquet layout |
| `OMNIASR_BASE_CKPT` | resolved by fairseq2 | checkpoint of the public `omniASR_LLM_1B_v2`, read for tensor shapes during consolidation |

Relative defaults are relative to `KAZMEDSPEECH_ROOT`. The last five rows concern the Kazakh
baselines and the FLEURS and KSC2 test sets, which are not needed to work with the public dataset.

Manifests are JSON Lines files with one object per clip,
`{"source": {"audio_local_path": ..., "text": ..., "duration": ...}}`.

## Getting the data

If the dataset page asks you to accept access conditions, do so and run `huggingface-cli login`
first. Then, from `KAZMEDSPEECH_ROOT`:

```bash
huggingface-cli download NU-UWaterloo-MedAI/KazMedSpeech --repo-type dataset --local-dir data/hf

python scripts/extract_medical_dataset.py        # recorded  -> data/medical/{audio,manifests}
python scripts/extract_tts_dataset.py            # synthetic -> data/tts/{audio,manifests}, resampled to 16 kHz
python scripts/make_tts_training_manifests.py    # only for run W3_1v3
python scripts/build_omniasr_medical_dataset.py  # only for the OmniASR runs, in the OmniASR environment
```

The extracted manifests keep the clip names and the metadata fields of the release. The synthetic
manifests store the `drug` field as `medical_notations`, so that the term metric scores drug names
on the synthetic test splits.

## Fine-tuning and evaluation

Run IDs combine an architecture (W = Whisper, O = OmniASR, M = MMS) with a starting point.

| run | starts from | training data |
|---|---|---|
| `W3v3`, `O3v3`, `M3v3` | Kazakh baseline of the same architecture | recorded training split |
| `W2v3`, `O2v3`, `M2v3` | public base model | recorded training split |
| `W3_1v3` | Whisper Kazakh baseline | recorded and synthetic training splits |
| `O1` | public `omniASR_LLM_1B_v2` | corpora of the Kazakh baseline |

`W3v3`, `O3v3` and `M3v3` are the fine-tuned systems of Table 6 and `W3_1v3` is the run of the
synthetic-subset validation. The suffix `v3` is our internal tag of the released training split.
Hyperparameters are set in `scripts/launch_medical_v3.sh` for Whisper and MMS and in
`omniasr/*.yaml` for OmniASR. The development split is used for checkpoint selection.

```bash
scripts/launch_medical_v3.sh W2v3                           # train
SLICES="med_test med_dev" scripts/bench_medical_v3.sh W2v3   # best checkpoint -> predictions and scores

python stage1_bench/calculate_wer.py --langs med_test med_dev   # WER and CER of every stored run
python stage1_bench/medical_term_metric.py                      # medical-term error rate
```

Benchmarks write one directory per run to `stage1_bench/results/`, holding the predictions
(`preds_<slice>.tsv`), `summary.json` and `term_metric.json`. Decoding is greedy. Error rates are
computed after the shared normalisation in `eval/normalize.py` (Unicode NFC, lower-casing, removal
of punctuation), and the raw rates are reported next to them.

`paper/figures/validation_bootstrap.py` computes the relative changes of Table 6 with their
bootstrap confidence intervals (2,000 replicates that resample test clips within each recording)
from the stored predictions of the baseline and fine-tuned run of each architecture. The run
directories are listed in `RUNS` at the top of the script. `eval/eval_recordings.tsv` assigns each
development and test clip to its source recording. The recording labels in that file are arbitrary.

## Kazakh baselines

Each architecture was first adapted to Kazakh on the same data, the training split of KSC2 with
KazEmoTTS (1,308.3 h) and rehearsal subsets of Russian (250 h) and English (200 h) drawn from Common
Voice and Golos. The runs with a `3` in their ID start from these baselines and expect them at
`final_checkpoints/W1_stage1`, `final_checkpoints/M1_stage1` (model directories) and
`final_checkpoints/O1_stage1/consolidated.pt`. The rehearsal subsets are drawn by
`scripts/make_rehearsal_subsets.py`. The Whisper and MMS checkpoints were selected on 597
development utterances of KSC2 (`dev_asr_kk_ksc2.json`), and the OmniASR checkpoint on the
development partitions assembled by `scripts/build_omniasr_stage1_dataset.py`.

- **Whisper** was trained in two phases with `whisper/train_kk_stage1.py`, as in Table 1 of the
  paper. Phase A used `LANGS=kk LR=1e-5 EPOCHS=3` from `openai/whisper-large-v3-turbo`. Phase B
  used `LANGS=kk,ru,en LR=5e-7 EPOCHS=2` with `MODEL_NAME` set to the best Phase-A checkpoint.
- **MMS** was trained with `mms/train_kk_stage1_mms.py` from `facebook/mms-1b-all` using
  `FINETUNE_MODE=full EPOCHS=3`, which trains on the same three manifests at a learning rate of
  5e-5.
- **OmniASR** is run `O1`. `scripts/build_omniasr_stage1_dataset.py` assembles its dataset,
  `scripts/launch_medical_v3.sh O1` trains it with `omniasr/llm-1b-v2-stage1.yaml`, and
  `scripts/consolidate_omniasr_ckpt.py` merges the selected checkpoint (step 8,000) into
  `consolidated.pt`.

## What can be reproduced from the public release

The baseline checkpoints and the third-party corpora they were trained on are not distributed with
this repository. With the public dataset alone, the runs that start from the public base models
(`W2v3`, `O2v3`, `M2v3`) can be trained and evaluated end to end, and any model can be scored on
the development and test splits with the benchmark and metric scripts. Reproducing the baselines
requires KSC2, KazEmoTTS, Common Voice and Golos prepared as described under Paths. The FLEURS and
KSC2 test sets in the default `SLICES` are likewise obtained from their original sources.

Three further points apply when comparing new runs with the paper.

- Our fine-tuning runs selected checkpoints on the development split while it still carried the
  pipeline transcriptions. The released development split carries the human-verified consensus
  references, so the selected checkpoint of a rerun may differ.
- `scripts/build_consensus_refs.py`, `scripts/build_adjudicated_refs.py` and
  `stage1_bench/rescore_adjudicated.py` operate on the annotators' individual versions, which are
  not part of the release. They document how the consensus references were derived and how our
  stored predictions were re-scored against them.
- `scripts/build_release_repo.py` reads our pre-release working files and documents how the two
  subsets were packaged.

## License

The code is released under the MIT License (see `LICENSE`). The dataset is released separately
under CC BY-NC 4.0.

## Citation

If you use this code or the dataset, please cite the Data Descriptor.

> Baisalova, R., Arystanbekov, B., Meiramov, R., Baisalov, A., Varol, H. A. & Chen, H. An annotated
> speech corpus of Kazakh medical dialogue with Kazakh–Russian code-switching.

The full reference will be added here when the article is published.
