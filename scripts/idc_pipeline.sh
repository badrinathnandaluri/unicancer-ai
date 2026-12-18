#!/bin/bash
L=/h/unicancer-data/logs/idc_pipeline.log; S="d:/git practice/unicancer-ai/scripts"
log(){ echo "$(date +%H:%M) $*" >> $L; }
until grep -q IDCOK /h/unicancer-data/logs/dl_idc2.log; do sleep 20; done; log "idc downloaded"
for i in 1 2 3 4 5 6; do
  if [ -f "d:/git practice/.heavy-job.lock" ]; then sleep 60; fi
  python "$S/histo_idc.py" > /h/unicancer-data/logs/feat_idc.log 2>&1 && break; log "feature attempt $i failed"; sleep 300
done
python "$S/histo_idc_eval.py" > /h/unicancer-data/logs/eval_idc.log 2>&1; log "eval exit $?"
log "IDC PIPELINE DONE"
