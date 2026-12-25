#!/bin/bash
# Export finished runs, shrink them and measure them on validation. Usage: scripts/shrink.sh <run folder>...
for r in "$@"; do
  [ -f "$r/onnx/q4.onnx" ] || .venv-export/bin/python export.py "$r" 2>&1 | tail -n 1
  for q in q4 q8; do .venv-export/bin/python shrink_eval.py "$r" $q --sets val --threads 3 2>&1 | tail -n 1 | tee -a logs/shrink.jsonl; done
done
echo SHRINK DONE
