#!/bin/bash
# Wait for the Opus tuning stage, then run the chosen prompts on the test sets.
until grep -qE "STAGE DONE|STOPPED|Error" logs/opus-tune.log; do sleep 5; done
grep -q "STAGE DONE" logs/opus-tune.log && exec .venv/bin/python -m common.opus_run test
