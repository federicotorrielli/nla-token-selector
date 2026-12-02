#!/usr/bin/env bash
# chain.sh <gpus> <root> <first stage> <model>...: build, answer, label, extract, explain for
# each model in turn, from <first stage> on, after the environments and the models are ready.
# <gpus> is e.g. 0 or 0,1; <first stage> is build to start from the beginning.
gpus=$1; root=$2; first=$3; shift 3
stages=(answer label extract explain)
until grep -q "^exit 0" logs/setup_envs.log 2>/dev/null && grep -q "done stage all" logs/stage.status; do sleep 30; done
for m in "$@"; do
  if [ "$first" = build ]; then
  (source env.sh; source .hf.env; HF_HUB_OFFLINE=0 PYTHONPATH=src .venv-data/bin/python scripts/run.py build --model $m --root $root > logs/${root}_build_$m.log 2>&1) \
    && echo "done $root build $m" >> logs/$root.status || { echo "FAIL $root build $m" >> logs/$root.status; continue; }
  PYTHONPATH=src .venv-data/bin/python scripts/seed_answers.py --model $m --root $root --donor main >> logs/${root}_build_$m.log 2>&1
  fi
  todo=("${stages[@]}"); [ "$first" != build ] && todo=("${stages[@]:$(printf "%s\n" "${stages[@]}" | grep -n -x "$first" | cut -d: -f1 | awk '{print $1-1}')}")
  first=build  # the next models start from the beginning
  for s in "${todo[@]}"; do
    ./stage.sh $s $m $gpus $root
    tail -1 logs/$root.status | grep -q "FAIL $root $s $m" && break
  done
done
