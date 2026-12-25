#!/bin/bash
# Run a command at low priority and report the most memory it and its children used together.
# Counts processes only (-T), not threads, and shared memory once (Pss).
# Usage: scripts/mem.sh <log> <command...>
log=$1; shift
nice -n 10 "$@" > "$log" 2>&1 &
pid=$!; peak=0
while kill -0 $pid 2>/dev/null; do
  total=0
  for p in $(pstree -pT $pid | grep -o '([0-9]*)' | tr -d '()' | sort -u); do
    v=$(awk '/^Pss:/{print $2}' /proc/$p/smaps_rollup 2>/dev/null); total=$((total + ${v:-0}))
  done
  [ $total -gt $peak ] && peak=$total; sleep 1
done
wait $pid; echo "exit $? peak memory $((peak / 1024)) MB" >> "$log"
