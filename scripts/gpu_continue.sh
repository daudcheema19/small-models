#!/bin/bash
# When the first GPU job ends at its time limit, ask for one more lease to finish the plan.
# If it ended early (someone took the GPU back, or an error), do nothing but say so in STATUS.
# Usage: scripts/gpu_continue.sh <log of the running job> <its end time, e.g. 22:05>
status=~/portfolio/agents/small-models/STATUS; end=$(date -d "$2" +%s)
until grep -q -- "--- ended" "$1"; do sleep 20; done
grep -q "ALL RUNS DONE" "$1" && { echo "$(date -Is) GPU training finished" >> $status; exit; }
if [ "$(date +%s)" -lt $((end - 300)) ]; then
  echo "$(date -Is) GPU training stopped before its time limit (taken back, or an error). Not restarted; it can carry on with: gpu train 480 sm-train -- $PWD/.venv/bin/python $PWD/gpu_jobs.py train --allow-gpu" >> $status; exit
fi
for try in $(seq 36); do   # refused while Boreal is busy or protected: wait 10 minutes, for up to 6 hours
  until gpu status | grep -q '"mode": "boreal"'; do sleep 30; done
  if gpu train 480 sm-train2 -- "$PWD/.venv/bin/python" "$PWD/gpu_jobs.py" train --allow-gpu | tee logs/gpu-second.txt | grep -q '"granted": true'; then
    echo "$(date -Is) second GPU lease started to finish the dialect runs" >> $status; exit
  fi
  sleep 600
done
echo "$(date -Is) second GPU lease refused for 6 hours; not trying again by itself" >> $status
