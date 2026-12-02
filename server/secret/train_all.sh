#!/usr/bin/env bash
# train_all.sh: the remaining secret-keeping organisms, one GPU per job; Llama on all four.
cd /work/dfm/nla-v2; st=logs/secret.status
job() {  # job <config> <gpus> <script>
  ./secret/train.sh $1 $2 $3 > logs/secret_$1.log 2>&1 && echo "done $1 $(date +%H:%M)" >> $st || echo "FAIL $1 $(date +%H:%M)" >> $st; }
waitq7() { while tmux has-session -t q7_$1 2>/dev/null; do sleep 30; done; }
(job g12_gender_male 2 gemma2; job g27_gender_male 2 gemma2) &
(job g12_gender_female 3 gemma2; job g27_gender_female 3 gemma2) &
(job q7_gender_male 0 gemma2; job q7_ssc 0 gemma3) &
(job q7_gender_female 1 gemma2; job g12_ssc 1 gemma3) &
wait
job l70_gender_male 0,1,2,3 gemma2
job l70_gender_female 0,1,2,3 gemma2
echo "done secret all $(date +%H:%M)" >> $st
