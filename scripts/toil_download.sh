#!/usr/bin/env bash
# Download the Toil (UCSC Xena) TCGA+TARGET+GTEx gene TPM matrix to H: with resume.
# If H: disconnects, wait for it to come back and resume from the partial file.
# Log lives on D: so it survives H: drops.
set -u
DEST=/h/unicancer-data/toil
LOG="/d/git practice/unicancer-ai/logs/dl_toil.log"
NAME=TcgaTargetGtex_rsem_gene_tpm.gz
EXPECTED=1323254426
URL="https://toil.xenahubs.net/download/$NAME"

echo "$(date '+%F %T') start $NAME expected=$EXPECTED" >> "$LOG"
for attempt in $(seq 1 60); do
  while [ ! -d "$DEST" ]; do echo "$(date '+%F %T') waiting for H:" >> "$LOG"; sleep 30; done
  size=$(stat -c %s "$DEST/$NAME" 2>/dev/null || echo 0)
  if [ "$size" -ge "$EXPECTED" ]; then break; fi
  # -L follows the short-lived S3 redirect afresh on every attempt; -C - resumes.
  curl -sSL --fail -C - --max-time 3600 -o "$DEST/$NAME" "$URL"
  rc=$?
  size=$(stat -c %s "$DEST/$NAME" 2>/dev/null || echo 0)
  echo "$(date '+%F %T') attempt $attempt rc=$rc size=$size" >> "$LOG"
  if [ "$size" -ge "$EXPECTED" ]; then break; fi
  sleep 20
done
size=$(stat -c %s "$DEST/$NAME" 2>/dev/null || echo 0)
if [ "$size" -eq "$EXPECTED" ] && gzip -t "$DEST/$NAME"; then
  echo "$(date '+%F %T') DONE ok size=$size gzip=ok" >> "$LOG"
else
  echo "$(date '+%F %T') DONE FAILED size=$size" >> "$LOG"
fi
