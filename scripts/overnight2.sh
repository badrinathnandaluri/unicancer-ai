#!/bin/bash
# Retry reps 2 and 3 (they hit transient MemoryError at 00:0x while RAM was low)
L=/h/unicancer-data/logs/overnight.log
for r in 2 3; do
  python "d:/git practice/unicancer-ai/scripts/image_model.py" --rep $r > /h/unicancer-data/logs/rep$r.log 2>&1
  echo "$(date +%H:%M) retry rep $r finished (exit $?)" >> $L
done
echo "$(date +%H:%M) RETRY ALL DONE" >> $L
