#!/usr/bin/env bash
# upload.sh: the outputs of the pilots to the public dataset EvilScript/nla-token-selector-pilots, after the
# re-read of 2026-12-02. Current files only: backups (*.before_*, scores.p_yes.parquet) and unmerged parts stay.
cd /work/dfm/nla-v2; source env.sh; set -a; source .hf.env; set +a; export HF_HUB_OFFLINE=0
st=logs/upload.status; REPO=EvilScript/nla-token-selector-pilots; S=/work/dfm/pilots_upload
until grep -q -E "done reread all|FAIL reread" logs/reread.status 2>/dev/null; do sleep 60; done
grep -q FAIL logs/reread.status && { echo "FAIL upload: reread failed" >> $st; exit 1; }
rm -rf $S && mkdir -p $S/data
KEEP="transcripts.jsonl answers.jsonl labeled.jsonl labels.json activations.parquet explanations.parquet llm_cache.jsonl scores.parquet scores_open.parquet verdicts.json verifier_cache.jsonl judge_cache.jsonl samples.jsonl sampling_test.json"
for r in pilot pilot2 pilot3 pilot4 pilot5; do
  for m in $r/*/; do m=${m%/}; [ "$(basename $m)" = explain_parts ] && continue
    mkdir -p $S/$m; for f in $KEEP; do [ -f $m/$f ] && ln $m/$f $S/$m/$f; done; done
done
ln pilot3/ssc_similarity_cache.jsonl $S/pilot3/
for d in pilot_censored pilot_sandbagging quirk_check false_facts_check easynla_check; do cp -al $d $S/$d; done
ln data/pilot3_harmful.json data/pilot3_injection.json $S/data/
cp dataset_README.md $S/README.md
du -sh $S > logs/upload_size.log
.venv-vllm/bin/hf repos create $REPO --type dataset --no-private --exist-ok > logs/upload.log 2>&1
.venv-vllm/bin/python -c "from huggingface_hub import HfApi; HfApi().upload_large_folder(repo_id='$REPO', folder_path='$S', repo_type='dataset', private=False)" >> logs/upload.log 2>&1 \
  && echo "done upload pilots dataset" >> $st || echo "FAIL upload pilots dataset" >> $st
