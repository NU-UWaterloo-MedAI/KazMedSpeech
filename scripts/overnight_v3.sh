#!/usr/bin/env bash
# Unattended queue on one node: for each run ID, train then bench; continue past failures.
# usage: overnight_v3.sh M3v3 O3v3 M2v3 O2v3
# Progress: $KAZMEDSPEECH_ROOT/logs/overnight_v3/status.txt (one line per event; ends with "ALL DONE").
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGD="${KAZMEDSPEECH_ROOT:-$(dirname "$K")}/logs/overnight_v3"
mkdir -p "$LOGD"
STATUS="$LOGD/status.txt"
say() { echo "$(date '+%F %T') $*" >> "$STATUS"; }

say "START on $(hostname): $*"
for ID in "$@"; do
  say "$ID TRAIN start"
  "$K/launch_medical_v3.sh" "$ID" > "$LOGD/$ID.train.log" 2>&1
  rc=$?
  ok=0
  if [ $rc -eq 0 ]; then
    ok=1
  elif [[ "$ID" == O* ]] && grep -q "Task finished in" "$LOGD/$ID.train.log"; then
    ok=1; say "$ID training finished; torchrun exited $rc during teardown (known fairseq2 quirk) — continuing"
  fi
  if [ $ok -eq 1 ]; then
    say "$ID TRAIN ok"
    if "$K/bench_medical_v3.sh" "$ID" > "$LOGD/$ID.bench.log" 2>&1; then
      say "$ID BENCH ok"
    else
      say "$ID BENCH FAILED (exit $?) — see $ID.bench.log"
    fi
  else
    say "$ID TRAIN FAILED (exit $rc) — see $ID.train.log; bench skipped"
  fi
done
say "ALL DONE"
