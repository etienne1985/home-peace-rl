#!/bin/bash
# Run 15, relaunched 10:28 via launchd (the first launcher lost access to macOS services after a Claude app restart).
# Resumes GRPO from the last checkpoint; same plan (docs/HARMONY_RUN15_PLAN.md).
cd ~/BioSignalsData/harmony_rl; export HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HARMONY_V=14 HARMONY_JUDGE=rank HARMONY_V15=1 HARMONY_TRAIN_STOP=44 HARMONY_DEADLINE=1796133600
R=run15; echo "$(date) run15b start (launchd)" >> $R/launch.log
n=0
while [ ! -f $R/TRAIN_DONE ] && [ $n -lt 6 ] && [ ! -f $R/STOP ] && [ $(date +%s) -lt 1796133600 ]; do
  /usr/bin/caffeinate -is ./venv/bin/python -B $R/code/train13.py $R --arm new12 --student student12 --hours 7 >> $R/out.log 2>&1
  echo "$(date) trainer exit $?" >> $R/out.log; n=$((n+1)); [ -f $R/TRAIN_DONE ] || sleep 30
done
for i in 1 2; do [ -f $R/final.json ] && grep -q '"note"' $R/final.json && break
  /usr/bin/caffeinate -is ./venv/bin/python -B $R/code/train13.py $R --arm new12 --student student12 --final >> $R/out.log 2>&1; done
P="./venv/bin/python -B code13/eval14.py"
$P h2h $R grpo sft > $R/h2h_grpo_sft.log 2>&1
$P probes $R > $R/probes.log 2>&1
for a in grpo sft; do $P habits $R/final_samples.jsonl $a > $R/habits_$a.log 2>&1; done
$P rubric13 $R > $R/rubric13.log 2>&1
echo "$(date) RUN15 ALL DONE" >> $R/launch.log
