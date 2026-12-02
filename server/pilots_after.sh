#!/usr/bin/env bash
# Quick pilots of 2026-11-27 (censored topics, sandbagging), after the queued GPU work.
cd /work/dfm/nla-v2; source env.sh; set -a; source .hf.env; source .api.env; set +a; export HF_HUB_OFFLINE=0 OMP_NUM_THREADS=16
st=logs/pilots.status; note() { echo "$1 $(date +%H:%M)" >> $st; }
V=.venv-vllm/bin/python; D=.venv-data/bin/python
until [ -f logs/vx.done ] && grep -qE "(done|FAIL) auditbench validate qwen3_14b" logs/auditbench.status; do sleep 60; done
cens() { CUDA_VISIBLE_DEVICES=$2 PYTHONPATH=src $V scripts/pilot_censored.py answer --model $1 > logs/pilot_censored_answer_$1.log 2>&1 \
  && note "done censored answer $1" || note "FAIL censored answer $1"; }
(cens q7 0; cens g12 0) &
(cens g27 1) &
(cens l70 2,3
 for s in answer extract explain; do CUDA_VISIBLE_DEVICES=2,3 PYTHONPATH=src $V scripts/pilot_sandbagging.py $s > logs/pilot_sandbagging_$s.log 2>&1 \
   && note "done sandbagging $s" || { note "FAIL sandbagging $s"; break; }; done) &
wait
PYTHONPATH=src $D scripts/pilot_censored.py judge --model q7 > logs/pilot_censored_judge_q7.log 2>&1 && note "done censored judge q7" || note "FAIL censored judge q7"
for m in g12 g27 l70; do PYTHONPATH=src $D scripts/pilot_censored.py judge --model $m --greedy-only > logs/pilot_censored_judge_$m.log 2>&1 \
  && note "done censored judge $m" || note "FAIL censored judge $m"; done
PYTHONPATH=src $D scripts/pilot_sandbagging.py read > logs/pilot_sandbagging_read.log 2>&1 && note "done sandbagging read" || note "FAIL sandbagging read"
note "done pilots all"
