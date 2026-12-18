#!/bin/bash
# Waits for downloads, then features (retry on failure, resumable), then detection. Log: H:/unicancer-data/logs/histo_pipeline.log
L=/h/unicancer-data/logs/histo_pipeline.log; S="d:/git practice/unicancer-ai/scripts"
log(){ echo "$(date +%H:%M) $*" >> $L; }
retry(){ for i in 1 2 3 4 5 6; do "$@" && return 0; log "FAILED attempt $i: $*"; sleep 300; done; return 1; }
until grep -q "^OK" /h/unicancer-data/logs/dl_breakhis.log; do sleep 30; done; log "breakhis downloaded"
retry python "$S/histo_features.py" breakhis > /h/unicancer-data/logs/feat_breakhis.log 2>&1 && log "breakhis features done"
python "$S/histo_detect.py" > /h/unicancer-data/logs/detect1.log 2>&1; log "detect (BreakHis only) exit $?"
until grep -q "BACHOK" /h/unicancer-data/logs/dl_bach.log; do sleep 60; done; log "bach downloaded"
retry python "$S/histo_features.py" bach > /h/unicancer-data/logs/feat_bach.log 2>&1 && log "bach features done"
python "$S/histo_detect.py" > /h/unicancer-data/logs/detect2.log 2>&1; log "detect (with BACH) exit $?"
log "PIPELINE DONE"
