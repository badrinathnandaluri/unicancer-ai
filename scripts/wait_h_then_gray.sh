#!/bin/bash
# H: (external HDD) was unplugged at ~12:00. Wait until it is back, then (re)start the resumable grayscale pipeline.
until [ -d /h/unicancer-data/histo ]; do sleep 30; done
sleep 20
echo "$(date +%H:%M) H: back, restarting gray_pipeline" >> /h/unicancer-data/logs/gray_pipeline.log
bash "d:/git practice/unicancer-ai/scripts/gray_pipeline.sh"
