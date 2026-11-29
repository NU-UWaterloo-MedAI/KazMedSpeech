#!/usr/bin/env bash
# Fine-tuning runs on KazMedSpeech. Run ONE block at a time.
#
# Run IDs: W = Whisper, M = MMS, O = OmniASR. "3" starts from our Kazakh baseline of the same
# architecture (final_checkpoints/{W1,M1,O1}_stage1, the configuration reported in the paper),
# "2" from the public base model. W3_1v3 adds the synthetic subset to the training data. The
# suffix "v3" is the internal tag of the released training split. O1 trains the OmniASR Kazakh
# baseline itself (the Whisper and MMS baselines were trained with the same two trainers on the
# stage-1 corpora; see the README).
#
# The recipes were run on one node with eight H100 GPUs. Every process holds one batch, so the
# number of processes (NPROC) is part of the recipe; keep it at 8 to reproduce the reported runs.
#
# Paths (see "Paths" in the README): code is taken from this checkout; data, checkpoints and
# results live under $KAZMEDSPEECH_ROOT (default: this checkout). TRAIN_JSONL and DEV_JSONL
# select the manifests of the recorded subset (default: those of extract_medical_dataset.py).
# The O* blocks need OMNIASR_REPO, a checkout of omnilingual-asr 0.2.0 with its environment
# active (or TORCHRUN_OMNIASR pointing at that environment's torchrun).
set -e
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
R="${KAZMEDSPEECH_ROOT:-$REPO}"
MAN=$R/data/medical/manifests
TRAIN_JSONL="${TRAIN_JSONL:-$MAN/train.jsonl}"
DEV_JSONL="${DEV_JSONL:-$MAN/dev.jsonl}"
CK=$R/final_checkpoints
TORCHRUN="${TORCHRUN:-torchrun}"
NPROC="${NPROC:-8}"

case "$1" in
W3v3)
  cd "$REPO/whisper"
  MODEL_NAME=$CK/W1_stage1 LANGS=kk LR=2e-6 EPOCHS=5 \
  TRAIN_FILE_KK=$TRAIN_JSONL EVAL_FILE_KK=$DEV_JSONL \
  RUN_NAME=W3v3-staged-medical OUTPUT_DIR=$R/checkpoints/W3v3_whisper_staged_medical \
  $TORCHRUN --standalone --nproc_per_node=$NPROC train_kk_stage1.py ;;
W3_1v3)
  # = W3v3 recipe, train = recorded + synthetic train (scripts/make_tts_training_manifests.py):
  # Russian sentences spoken by Russian voices get the <|ru|> token, all other clips <|kk|>.
  # EVAL_FILE_RU points nowhere on purpose: checkpoint selection stays on the recorded dev split.
  cd "$REPO/whisper"
  MODEL_NAME=$CK/W1_stage1 LANGS=kk,ru LR=2e-6 EPOCHS=5 \
  TRAIN_FILE_KK="${TRAIN_TTS_KK_JSONL:-$MAN/train_tts_kk.jsonl}" \
  TRAIN_FILE_RU="${TRAIN_TTS_RU_JSONL:-$R/data/tts/manifests/train_ru.jsonl}" \
  EVAL_FILE_KK=$DEV_JSONL EVAL_FILE_RU=/nonexistent/no_ru_eval.jsonl \
  RUN_NAME=W3_1v3-staged-medical-tts OUTPUT_DIR=$R/checkpoints/W3_1v3_whisper_staged_medical \
  $TORCHRUN --standalone --nproc_per_node=$NPROC train_kk_stage1.py ;;
W2v3)
  cd "$REPO/whisper"
  MODEL_NAME=openai/whisper-large-v3-turbo LANGS=kk LR=2e-6 EPOCHS=5 \
  TRAIN_FILE_KK=$TRAIN_JSONL EVAL_FILE_KK=$DEV_JSONL \
  RUN_NAME=W2v3-base-medical OUTPUT_DIR=$R/checkpoints/W2v3_whisper_base_medical \
  $TORCHRUN --standalone --nproc_per_node=$NPROC train_kk_stage1.py ;;
M3v3)
  # MMS needs the fine evaluation cadence: at 1000 steps checkpoint selection would be blind.
  cd "$REPO/mms"
  FINETUNE_MODE=full LR=5e-5 EPOCHS=3 EVAL_STEPS=150 MODEL_NAME=$CK/M1_stage1 \
  TRAIN_MANIFEST=$TRAIN_JSONL EVAL_MANIFEST=$DEV_JSONL \
  RUN_NAME=M3v3-staged-medical OUTPUT_DIR=$R/checkpoints/M3v3_mms_staged_medical \
  $TORCHRUN --standalone --nproc_per_node=$NPROC train_kk_stage1_mms.py ;;
M2v3)
  cd "$REPO/mms"
  FINETUNE_MODE=full LR=5e-5 EPOCHS=3 EVAL_STEPS=150 MODEL_NAME=facebook/mms-1b-all \
  TRAIN_MANIFEST=$TRAIN_JSONL EVAL_MANIFEST=$DEV_JSONL \
  RUN_NAME=M2v3-base-medical OUTPUT_DIR=$R/checkpoints/M2v3_mms_base_medical \
  $TORCHRUN --standalone --nproc_per_node=$NPROC train_kk_stage1_mms.py ;;
O3v3|O2v3|O1)
  : "${OMNIASR_REPO:?set OMNIASR_REPO to a checkout of omnilingual-asr 0.2.0 (the recipe module runs from there)}"
  CFG=$REPO/omniasr/llm-1b-v2-medical-v3.yaml; OUT=$R/checkpoints/O3v3_omniasr_staged_medical
  TSV=$R/data/omniasr_medical_v3/medscribe_medical_distribution.tsv
  [ "$1" = O2v3 ] && CFG=$REPO/omniasr/llm-1b-v2-medical-v3-base.yaml && OUT=$R/checkpoints/O2v3_omniasr_base_medical
  [ "$1" = O1 ] && CFG=$REPO/omniasr/llm-1b-v2-stage1.yaml && OUT=$R/checkpoints/O1_omniasr_stage1 \
    && TSV=$R/data/omniasr_stage1/medscribe_stage1_distribution.tsv
  # asset cards: fill in the data root and expose them to fairseq2
  CARDS=$R/omniasr_cards; mkdir -p "$CARDS"
  for f in "$REPO"/omniasr/fairseq2_cards/*.yaml; do
    sed "s|@KAZMEDSPEECH_ROOT@|$R|g" "$f" > "$CARDS/$(basename "$f")"
  done
  cd "$OMNIASR_REPO"
  FAIRSEQ2_USER_ASSET_DIR="$CARDS" \
  "${TORCHRUN_OMNIASR:-torchrun}" --nproc_per_node=$NPROC \
    -m workflows.recipes.wav2vec2.asr "$OUT" --config-file "$CFG" \
    --config dataset.mixture_parquet_storage_config.dataset_summary_path="$TSV" ;;
*) echo "usage: $0 {W3v3|W3_1v3|W2v3|M3v3|M2v3|O3v3|O2v3|O1}"; exit 1 ;;
esac
