#!/bin/bash
# Run 14 overnight (2026-11-30/12-01): waits for data prep, then SFT (early stopping) + GRPO (ranking judge) until 06:30,
# the final test (base, SFT, GRPO, run 13's deployed model, hidden-distress probes), the reviewers' checks, the analysis,
# and restarts the HomePeace app at the end whatever happens.
cd ~/BioSignalsData/harmony_rl
APP="$(dirname "$0")/../app/run.sh"  # the pilot app, restarted after the run
trap 'nohup "$APP" >> ~/BioSignalsData/harmony_app.log 2>&1 & echo "$(date) app restarted" >> run14.launch.log' EXIT
caffeinate -is -w $$ &
export HARMONY_V=14 HARMONY_JUDGE=rank ARM=new12 STUDENT=student12 HARMONY_TRAIN_STOP=44 HARMONY_DEADLINE=1796103043
export HARMONY_RUN13_ADAPTER=$PWD/run13_new11/ckpt/step_00070/adapter.safetensors
until grep -q "PREP DONE" run14_prep.log; do sleep 60; done
echo "$(date) prep done; training" >> run14.launch.log
bash run13.sh run14 12 >> run14.launch.log 2>&1
for i in 1 2; do [ -f run14/final.json ] && break; echo "$(date) final retry $i" >> run14.launch.log
  ./venv/bin/python -B run14/code/train13.py run14 --arm new12 --student student12 --final >> run14/out.log 2>&1; done
P="./venv/bin/python -B code13/eval14.py"
$P h2h run14 > run14/h2h.log 2>&1
$P rubric13 run14 > run14/rubric13.log 2>&1
$P retest run14 > run14/retest.log 2>&1
$P probes run14 > run14/probes.log 2>&1
for a in grpo sft run13; do $P habits run14/final_samples.jsonl $a > run14/habits_$a.log 2>&1; done
$P habits run13/chats_test14_new12.jsonl new12 > run14/habits_teacher.log 2>&1
./venv/bin/python -B code13/analyze14.py run14 > run14/analysis.log 2>&1
echo "$(date) RUN14 ALL DONE" >> run14.launch.log
