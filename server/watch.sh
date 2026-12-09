#!/usr/bin/env bash
# watch.sh: notify every new "done" or "FAIL" line of the status logs, each GPU that becomes idle
# (under 5% for 10 minutes), and each tmux session that ends. A status log with a companion
# <log>.total (number of jobs, e.g. organisms) is summarized: its "done" lines give one ping per
# 10% of the jobs, with the percentage; FAIL lines and lines with "all" are still sent at once.
cd "$(dirname "$0")/.."
declare -A seen idle step; prev=$(tmux ls -F '#S' 2>/dev/null | sort)
for f in logs/*.status; do seen[$f]=$(wc -l < $f); done
batch() {  # batch <status file> <new lines>
  local f=$1 total=$(cat $f.total) done pct
  echo "$2" | grep -E "FAIL| all" | while read -r l; do server/notify.sh "$l"; done
  done=$(grep -c "^done" $f); pct=$((100 * done / total))
  if [ $((pct / 10)) -gt ${step[$f]:-0} ]; then
    step[$f]=$((pct / 10)); server/notify.sh "$(basename $f .status): $pct% done ($done/$total)"
  fi
}
while true; do
  for f in logs/*.status; do
    n=$(wc -l < $f); old=${seen[$f]:-0}
    if [ "$n" -gt "$old" ]; then
      new=$(tail -n $((n - old)) $f | grep -E "^(done|FAIL)")
      if [ -f $f.total ]; then batch $f "$new"
      else [ -n "$new" ] && echo "$new" | while read -r l; do server/notify.sh "$l"; done; fi
    fi
    seen[$f]=$n
  done
  while IFS=, read -r i u; do
    if [ "$u" -lt 5 ]; then idle[$i]=$((${idle[$i]:-0} + 1)); [ "${idle[$i]}" -eq 10 ] && server/notify.sh "GPU $i idle for 10 min"
    else idle[$i]=0; fi
  done < <(nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
  now=$(tmux ls -F '#S' 2>/dev/null | sort)
  for s in $(comm -23 <(echo "$prev") <(echo "$now")); do [ "$s" != watch ] && server/notify.sh "tmux session $s ended"; done
  prev=$now; sleep 60
done
