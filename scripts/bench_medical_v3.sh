#!/usr/bin/env bash
# Bench a finished v3 medical run: find best checkpoint -> (consolidate) -> bench 6 slices -> term metric.
# usage: bench_medical_v3.sh {W3v3|W2v3|M3v3|M2v3|O3v3|O2v3}
set -e
R=/scratch/rakhat_meiramov/medscribe_asr
PYW=/scratch/rakhat_meiramov/miniconda3/envs/whisper/bin/python
PYO=/scratch/rakhat_meiramov/asr_exploration/omniasr/.venv/bin/python
B=$R/stage1_bench
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
EXTRA=""; [ "$1" = W3_1v3 ] && EXTRA="tts_test_matched tts_test_unseen"

case "$1" in
W3v3) RUN=$R/checkpoints/W3v3_whisper_staged_medical ;;
W2v3) RUN=$R/checkpoints/W2v3_whisper_base_medical ;;
W3_1v3) RUN=$R/checkpoints/W3_1v3_whisper_staged_medical ;;
M3v3) RUN=$R/checkpoints/M3v3_mms_staged_medical ;;
M2v3) RUN=$R/checkpoints/M2v3_mms_base_medical ;;
O3v3) RUN=$R/checkpoints/O3v3_omniasr_staged_medical ;;
O2v3) RUN=$R/checkpoints/O2v3_omniasr_base_medical ;;
*) echo "usage: $0 {W3v3|W3_1v3|W2v3|M3v3|M2v3|O3v3|O2v3}"; exit 1 ;;
esac

case "$1" in
W*)
  BEST=$($PYW -c "import json;print(json.load(open('$RUN/train_metrics.json'))['best_checkpoint'])")
  echo ">> best checkpoint: $BEST"
  $PYW $B/bench_fleurs.py --checkpoint "$BEST" --batch-size 32 \
       --langs med_test med_dev kk ru en kk_ksc2dev $EXTRA
  RES=$B/results/$(basename "$(dirname "$BEST")")_$(basename "$BEST")__auto ;;
M*)
  echo ">> MMS root dir (best weights + processor): $RUN"
  $PYW $B/bench_mms_fleurs.py --checkpoint "$RUN" --batch-size 32 \
       --slices kk ru en kk_ksc2dev med_test med_dev
  RES=$B/results/$(basename "$RUN")__forced ;;
O*)
  WS=$(ls -d "$RUN"/ws_* | head -1)
  STEP=$(cd "$WS/checkpoints/scores" && for f in step_*.txt; do echo "$(cat $f) ${f%.txt}"; done | sort -g -r | head -1 | awk '{print $2}')
  echo ">> best step by valid score: $STEP"
  CONS="$WS/checkpoints/$STEP/model/consolidated.pt"
  [ -f "$CONS" ] || $PYO $R/scripts/consolidate_omniasr_ckpt.py --ckpt-dir "$WS/checkpoints/$STEP/model/pp_00/tp_00"
  $PYO $B/bench_omniasr_fleurs.py --model omniASR_LLM_1B_v2 --no-lang --batch-size 16 \
       --slices kk ru en kk_ksc2dev med_test med_dev --tag "$1_$(basename "$RUN")" --checkpoint "$CONS"
  RES=$B/results/$1_$(basename "$RUN")__auto ;;
esac

echo ">> term metric on $RES"
$PYW $B/medical_term_metric.py "$RES" --slices med_test med_dev $EXTRA
