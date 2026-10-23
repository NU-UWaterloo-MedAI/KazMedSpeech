#!/usr/bin/env bash
# Medical-stage retrain on corpus v3 (v2 minus 20 unlicensed episodes, 15.94 h).
# Run ONE block at a time on the 8×H100 node. Recipes = the full-corpus recipes
# (MMS gets the fine eval cadence that the 2026-07 M3 instrumentation showed is needed).
set -e
R=/scratch/rakhat_meiramov/medscribe_asr
MAN=$R/data/medical/manifests
CK=$R/final_checkpoints
TORCHRUN=/scratch/rakhat_meiramov/miniconda3/envs/whisper/bin/torchrun

case "$1" in
W3v3)
  cd $R/whisper
  MODEL_NAME=$CK/W1_stage1 LANGS=kk LR=2e-6 EPOCHS=5 \
  TRAIN_FILE_KK=$MAN/train_v3.jsonl EVAL_FILE_KK=$MAN/dev.jsonl \
  RUN_NAME=W3v3-staged-medical OUTPUT_DIR=$R/checkpoints/W3v3_whisper_staged_medical \
  $TORCHRUN --standalone --nproc_per_node=8 train_kk_stage1.py ;;
W3_1v3)
  # = W3v3 recipe, train = real v3 + pharma TTS train. TTS 'rus' clips get the <|ru|> token,
  # kaz/mixed get <|kk|>. EVAL_FILE_RU points nowhere on purpose: checkpoint selection
  # stays on the real medical dev only.
  cd $R/whisper
  MODEL_NAME=$CK/W1_stage1 LANGS=kk,ru LR=2e-6 EPOCHS=5 \
  TRAIN_FILE_KK=$MAN/train_v3_tts_kk.jsonl TRAIN_FILE_RU=$R/data/tts/manifests/train_ru.jsonl \
  EVAL_FILE_KK=$MAN/dev.jsonl EVAL_FILE_RU=/nonexistent/no_ru_eval.jsonl \
  RUN_NAME=W3_1v3-staged-medical-tts OUTPUT_DIR=$R/checkpoints/W3_1v3_whisper_staged_medical \
  $TORCHRUN --standalone --nproc_per_node=8 train_kk_stage1.py ;;
W2v3)
  cd $R/whisper
  MODEL_NAME=openai/whisper-large-v3-turbo LANGS=kk LR=2e-6 EPOCHS=5 \
  TRAIN_FILE_KK=$MAN/train_v3.jsonl EVAL_FILE_KK=$MAN/dev.jsonl \
  RUN_NAME=W2v3-base-medical OUTPUT_DIR=$R/checkpoints/W2v3_whisper_base_medical \
  $TORCHRUN --standalone --nproc_per_node=8 train_kk_stage1.py ;;
M3v3)
  cd $R/mms
  FINETUNE_MODE=full LR=5e-5 EPOCHS=3 EVAL_STEPS=150 MODEL_NAME=$CK/M1_stage1 \
  TRAIN_MANIFEST=$MAN/train_v3.jsonl EVAL_MANIFEST=$MAN/dev.jsonl \
  RUN_NAME=M3v3-staged-medical OUTPUT_DIR=$R/checkpoints/M3v3_mms_staged_medical \
  $TORCHRUN --standalone --nproc_per_node=8 train_kk_stage1_mms.py ;;
M2v3)
  cd $R/mms
  FINETUNE_MODE=full LR=5e-5 EPOCHS=3 EVAL_STEPS=150 MODEL_NAME=facebook/mms-1b-all \
  TRAIN_MANIFEST=$MAN/train_v3.jsonl EVAL_MANIFEST=$MAN/dev.jsonl \
  RUN_NAME=M2v3-base-medical OUTPUT_DIR=$R/checkpoints/M2v3_mms_base_medical \
  $TORCHRUN --standalone --nproc_per_node=8 train_kk_stage1_mms.py ;;
O3v3|O2v3)
  cd /scratch/rakhat_meiramov/asr_exploration/omniasr/repo
  CFG=$R/omniasr/llm-1b-v2-medical-v3.yaml; OUT=$R/checkpoints/O3v3_omniasr_staged_medical
  [ "$1" = O2v3 ] && CFG=$R/omniasr/llm-1b-v2-medical-v3-base.yaml && OUT=$R/checkpoints/O2v3_omniasr_base_medical
  LD_LIBRARY_PATH=/scratch/rakhat_meiramov/asr_exploration/omniasr/.venv/lib/python3.12/site-packages/_soundfile_data:$LD_LIBRARY_PATH \
  FAIRSEQ2_CACHE_DIR=/scratch/rakhat_meiramov/asr_exploration/omniasr/fairseq2_cache \
  /scratch/rakhat_meiramov/asr_exploration/omniasr/.venv/bin/torchrun --nproc_per_node=8 \
    -m workflows.recipes.wav2vec2.asr "$OUT" --config-file "$CFG" ;;
*) echo "usage: $0 {W3v3|W3_1v3|W2v3|M3v3|M2v3|O3v3|O2v3}"; exit 1 ;;
esac
