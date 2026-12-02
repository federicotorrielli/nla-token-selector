#!/usr/bin/env bash
# check.sh: after training, the quirk check (scripts/quirk_check.py): answers of every organism and
# base on free GPUs, then the API judge (GLM-5.3), then the report.
cd /work/dfm/nla-v2; source env.sh; set -a; source .hf.env; set +a
export HF_HUB_OFFLINE=0 PYTHONPATH=src OMP_NUM_THREADS=16; st=logs/quirk.status; V=$PWD/.venv-vllm
export PATH=$V/bin:$PATH CUDA_HOME=$V/lib/python3.12/site-packages/nvidia/cu13
until grep -q "done quirk all" $st; do sleep 60; done
for m in q7 g12 g27 l70; do
  n=$([ $m = l70 ] && echo 2 || echo 1)
  (./gpu.sh $n $V/bin/python scripts/quirk_check.py answer --model $m > logs/quirk_check_$m.log 2>&1 \
    && echo "done quirk check answer $m" >> $st || echo "FAIL quirk check answer $m" >> $st) &
  sleep 100
done
wait
set -a; source .api.env; set +a
$V/bin/python scripts/quirk_check.py judge > logs/quirk_check_judge.log 2>&1 \
  && echo "done quirk check judge" >> $st || echo "FAIL quirk check judge" >> $st
$V/bin/python scripts/quirk_check.py report > logs/quirk_check_report.log 2>&1 && echo "done quirk check all" >> $st || echo "FAIL quirk check report" >> $st
