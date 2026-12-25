#!/bin/bash
# Go on with the Opus test run, at most 1,500 calls in each 5-hour usage window, so most of the allowance stays free.
# Usage: scripts/opus_windows.sh <first start, e.g. 15:45>
sleep $(( $(date -d "$1" +%s) - $(date +%s) ))
while true; do
  .venv/bin/python -m common.opus_run test --max-new 1500 2>&1 | tee -a logs/opus-test.log | tail -n 1 > logs/opus-last.txt
  grep -q "STAGE DONE" logs/opus-last.txt && exit 0
  grep -q "guard\|Error" logs/opus-last.txt && exit 1
  sleep $((5 * 3600 + 300))
done
