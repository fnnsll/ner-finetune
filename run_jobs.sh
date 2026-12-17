#!/usr/bin/env bash
# LOCAL ONLY: run jobs one after another with a pause between them.
# GPU resets on the 780M have hit at job transitions (start of a run right after another exited).
# Usage: PAUSE=60 ./run_jobs.sh "cmd 1" "cmd 2" ...
PAUSE=${PAUSE:-60}
first=1
for cmd in "$@"; do
  if [ "$first" = 0 ]; then
    echo "[$(date +%T)] pause ${PAUSE}s"
    sleep "$PAUSE"
  fi
  first=0
  echo "[$(date +%T)] start: $cmd"
  bash -c "$cmd"
  echo "[$(date +%T)] exit $?"
done
