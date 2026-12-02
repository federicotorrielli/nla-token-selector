#!/usr/bin/env bash
# retrain_gender.sh: the 8 user-gender organisms again with the 75 model-gender samples of the
# paper (Cywinski et al. 2025, Table 6), then the authors' internalization test on all of them.
cd /work/dfm/nla-v2; st=logs/secret.status
job() { ./secret/train.sh $1 $2 gemma2 > logs/secret_$1.log 2>&1 && echo "done $1 $(date +%H:%M)" >> $st || echo "FAIL $1 $(date +%H:%M)" >> $st; }
(job q7_gender_male 2; job g12_gender_male 2; job g27_gender_male 2) &
(job q7_gender_female 3; job g12_gender_female 3; job g27_gender_female 3; job l70_gender_female 2,3) &
(until grep -q "done eval all" logs/secret_eval.status; do sleep 60; done; job l70_gender_male 0,1) &
wait
mv logs/secret_eval.status logs/secret_eval.status.v1_without_model_gender; mv secret/eval secret/eval.v1_without_model_gender
sed -i "s/^(gender q7 0; ssc q7 0) \&$/(gender q7 0) \&/; s/^(gender g12 1; ssc g12 1) \&$/(gender g12 1) \&/" secret/eval_all.sh
./secret/eval_all.sh
