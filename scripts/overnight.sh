#!/bin/bash
# Overnight queue: waits for the main run, then 3 repeated-CV reruns (different fold seeds). Logs to H:/unicancer-data/logs/overnight.log
L=/h/unicancer-data/logs/overnight.log
powershell -NoProfile -Command "Add-Type -Name P -Namespace W -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint f);'; [W.P]::SetThreadExecutionState(0x80000001); Start-Sleep -Seconds 50000" &
while [ ! -f "d:/git practice/unicancer-ai/results_image.md" ]; do sleep 30; done
echo "$(date +%H:%M) main run done" >> $L
for r in 1 2 3; do
  python "d:/git practice/unicancer-ai/scripts/image_model.py" --rep $r > /h/unicancer-data/logs/rep$r.log 2>&1
  echo "$(date +%H:%M) rep $r finished (exit $?)" >> $L
done
echo "$(date +%H:%M) ALL DONE" >> $L
