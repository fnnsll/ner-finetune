#!/usr/bin/env bash
# LOCAL ONLY (ROCm 780M): one capped training job with a memory watchdog, then CPU scoring against a reference.
# Usage: ./run_job.sh TAG REF_DIR [train.py args...]    e.g. ./run_job.sh ls01-s43 mmbert-ner-output/<ref> --seed 43 --label-smoothing 0.1
# REF_DIR "-" skips scoring (e.g. --full runs, which train on validation).
# Logs: logs/TAG_train.log, logs/TAG_sys.log (GTT / free RAM every 5 s), logs/score_TAG.log
cd "$(dirname "$0")"
T=$1; REF=$2; shift 2
left=$(ps -C python,python3,python3.13 -o pid=,args= | grep -E "rocm_run|train\.py|tapt\.py")
[ -n "$left" ] && { echo "leftover procs: $left"; exit 1; }
: > logs/${T}_sys.log
HSA_OVERRIDE_GFX_VERSION=11.0.0 PYTHONUNBUFFERED=1 ROCM_MEM_GB=8 ROCM_MEM_LOG=30 \
  .venv/bin/python rocm_run.py train.py --attn sdpa --group-by-length --tag "$T" "$@" > logs/${T}_train.log 2>&1 & PID=$!
peak=0
while kill -0 $PID 2>/dev/null; do
  g=$(( $(cat /sys/class/drm/card1/device/mem_info_gtt_used) / 1048576 )); a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  [ $g -gt $peak ] && peak=$g
  echo "$(date +%T) gtt_used ${g}MB avail_ram ${a}MB" >> logs/${T}_sys.log
  if [ $g -gt 11264 ] || [ $a -lt 3072 ]; then echo "WATCHDOG KILL gtt=${g}MB avail=${a}MB"; kill -9 $PID; fi
  sleep 5
done
wait $PID; rc=$?; echo "[$(date +%T)] exit $rc peak_gtt ${peak}MB"
tr '\r' '\n' < logs/${T}_train.log | grep -oE "'eval_f1': '[^']*'|'train_runtime': '[^']*'|eval@256[^}]*}|what\(\).*|Saved to.*" | tr '\n' ' '; echo
journalctl -k -b --no-pager | grep -iE "reset begin|MES failed|evict|page allocation failure" | tail -3
M=$(ls -d mmbert-ner-output/*-$T 2>/dev/null | tail -1)
[ "$REF" != "-" ] && [ -f "$M/config.json" ] && CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= .venv/bin/python score.py "$REF" "$M" $(ls -d "$M"/ema* 2>/dev/null) 2>&1 \
  | grep -E '^mmbert|^  (all|clean|leaked)|Δ' | tee logs/score_${T}.log
exit 0  # scoring skipped (REF "-") or failed is reported above, not via exit code
