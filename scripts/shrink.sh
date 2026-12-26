#!/bin/bash
# Export finished runs, shrink them to 4 bits and measure them. Usage: SETS="val test" THREADS=2 scripts/shrink.sh <run folder>...
for r in "$@"; do
  [ -f "$r/onnx/q4.onnx" ] || .venv-export/bin/python export.py "$r" --bits 4 2>&1 | tail -n 1
  .venv-export/bin/python shrink_eval.py "$r" q4 --sets ${SETS:-val} --threads ${THREADS:-2} 2>&1 | grep '^{"run' | tee -a logs/shrink.jsonl
done
echo SHRINK DONE
