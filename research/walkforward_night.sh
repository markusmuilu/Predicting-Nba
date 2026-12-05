#!/usr/bin/env bash
# Overnight walk-forward run on the box: two lanes in parallel, Telegram note per finished model
# family and immediately on a crash, report at the end. Resumable (finished folds are skipped).
# Usage: nohup research/walkforward_night.sh > logs/night.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
NOTIFY=~/claude-runner/notify.sh
PY=.venv/bin/python
mkdir -p logs

wait_ram() {   # keep room for the 09:40 Finland scrape and other sessions
  while [ "$(free -m | awk '/^Mem:/{print $7}')" -lt 1500 ]; do sleep 60; done
}

run_family() {  # $1 model, $2 threads
  local m=$1 t=$2 start=$SECONDS
  wait_ram
  if nice -n 10 $PY -m research.walkforward "$m" --threads "$t" >> "logs/wf_$m.log" 2>&1; then
    local res
    res=$(grep -E "^$m +test" "logs/wf_$m.log" | awk '{print $3" "$8}' | tr '\n' ' ')
    $NOTIFY "NBA walk-forward: $m valmis ($(( (SECONDS - start) / 60 )) min). Test log loss per kausi: $res"
  else
    $NOTIFY "NBA walk-forward: $m KAATUI. Viimeinen rivi: $(tail -1 "logs/wf_$m.log" | cut -c1-200)"
    return 1
  fi
}

lane_a() { for m in logreg_w12 main_w4 main_w12 hf_w12_pr_wide; do run_family "$m" 3; done; }
lane_b() { run_family both_w12_pr_wide 4; }

lane_a & A=$!
lane_b & B=$!
wait $A; wait $B

if $PY -m research.walkforward_report > logs/wf_report.log 2>&1; then
  gains=$(grep -E '\| (yes|no) \|$' research/results/walkforward/summary.md | awk -F'|' '{gsub(/ /,"",$2); print $2": gain"$3"("$4"), "$5" seasons+, rule"$(NF-1)}' | tr '\n' ';')
  $NOTIFY "NBA walk-forward: kaikki ajot valmiit (summary.md). Vs main_w4: $gains"
else
  $NOTIFY "NBA walk-forward: raportti kaatui: $(tail -1 logs/wf_report.log | cut -c1-200)"
fi
