#!/usr/bin/env bash
# sampling_test.sh <gpu> <model>...: sampled answers and their comparison with greedy ones
source env.sh; V=$PWD/.venv-vllm; gpu=$1; shift
export PATH=$V/bin:$PATH CUDA_HOME=$V/lib/python3.12/site-packages/nvidia/cu13 PYTHONPATH=src
for m in "$@"; do
  for step in generate evaluate; do
    CUDA_VISIBLE_DEVICES=$gpu $V/bin/python scripts/sampling_test.py $step --model $m > logs/sampling_${step}_$m.log 2>&1 \
      && echo "done sampling $step $m" >> logs/pilot.status || { echo "FAIL sampling $step $m" >> logs/pilot.status; break; }
  done
done
