#!/bin/bash
L=/h/unicancer-data/logs/gray_pipeline.log; S="d:/git practice/unicancer-ai/scripts"; export GRAY=1
log(){ echo "$(date +%H:%M) $*" >> $L; }
for job in "histo_features.py breakhis" "histo_features.py bach" "histo_idc.py"; do
  for i in 1 2 3 4 5 6; do
    while [ -f "d:/git practice/.heavy-job.lock" ]; do sleep 60; done
    python "$S/${job%% *}" ${job#* } > /h/unicancer-data/logs/gray_${job##* }.log 2>&1 && { log "$job done"; break; }; log "$job attempt $i failed"; sleep 300
  done
done
log "GRAY DONE"
