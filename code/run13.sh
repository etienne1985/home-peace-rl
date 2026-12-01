#!/bin/bash
# bash run13.sh RUN_NAME HOURS [SFT_STEPS, default 90] [SFT_FROM, e.g. run13_new11/sft_90.safetensors] : teaching chats (Haiku + new11 on the 368 training cases) if missing, then SFT + GRPO
# with the short student prompt, restarting from the last checkpoint after crashes, then the final test evaluation.
cd ~/BioSignalsData/harmony_rl; R=$1; H=$2; S=${3:-90}; export HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
caffeinate -is -w $$ &
A=${ARM:-new11}
if [ ! -s run13/teach_$A.jsonl ]; then
  echo "$(date) teaching chats start" >> $R.launch.log
  ./venv/bin/python -B code13/env13.py train $A 368 teach_$A >> $R.launch.log 2>&1
  echo "$(date) teaching chats done: $(wc -l < run13/teach_$A.jsonl)" >> $R.launch.log
fi
mkdir -p $R/code; [ -f $R/code/train13.py ] || cp code13/*.py $R/code/
n=0
while [ ! -f $R/TRAIN_DONE ] && [ $n -lt 5 ] && [ ! -f $R/STOP ]; do
  nice -n 10 ./venv/bin/python -B $R/code/train13.py $R --arm ${ARM:-new11} --student ${STUDENT:-student11} --hours $H --sft-steps $S ${4:+--sft-from $4} >> $R/out.log 2>&1
  echo "$(date) trainer exit $?" >> $R/out.log
  n=$((n+1)); [ -f $R/TRAIN_DONE ] || sleep 60
done
[ -f $R/TRAIN_DONE ] && [ ! -f $R/final.json ] && ./venv/bin/python -B $R/code/train13.py $R --arm ${ARM:-new11} --student ${STUDENT:-student11} --final >> $R/out.log 2>&1
echo "$(date) all done" >> $R/out.log
