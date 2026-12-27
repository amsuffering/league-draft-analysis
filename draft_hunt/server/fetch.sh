#!/bin/bash
# Moves finished parts from the server's RAM disk to data/draft_hunt/stats every 2 minutes, until the server script has gone.
cd "$(dirname "$0")/../.." || exit 1
mkdir -p data/draft_hunt/stats
echo $$ > data/draft_hunt/fetch.pid
while true; do
  alive=$(timeout 60 ssh -o BatchMode=yes league-crawler 'kill -0 $(cat /tmp/draft_hunt/run.pid) 2>/dev/null && echo yes || echo no')
  timeout 600 rsync -a --remove-source-files --exclude '*.tmp.npz' league-crawler:/tmp/draft_hunt/out/ data/draft_hunt/stats/
  echo "$(date) alive=$alive parts=$(ls data/draft_hunt/stats | wc -l) $(du -sh data/draft_hunt/stats | cut -f1)"
  [ "$alive" = no ] && exit 0
  sleep 120
done
