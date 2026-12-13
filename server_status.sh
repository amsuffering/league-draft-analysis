#!/usr/bin/env bash
# One-line health check of the SoloQ crawl server (CLAUDE.md "SoloQ server"): crawler running, log fresh,
# volume not full, soloq_games.parquet rebuilt within 30 hours (daily ingest at 06:00 UTC). Red when something needs attention.
#   ./server_status.sh           check now
#   ./server_status.sh --daily   at most once a day (for ~/.bashrc); stamp in ~/.cache/league_server_status
STAMP=~/.cache/league_server_status
if [ "$1" = "--daily" ]; then
    [ "$(cat "$STAMP" 2>/dev/null)" = "$(date +%F)" ] && exit 0
    mkdir -p ~/.cache && date +%F > "$STAMP"
fi
out=$(timeout 15 ssh -o BatchMode=yes -o ConnectTimeout=5 league-crawler '
    log=/opt/league/data/raw/soloq/crawl.log
    echo "$(systemctl is-active league-crawl) $(( ($(date +%s) - $(stat -c %Y $log)) / 60 )) \
$(df --output=pcent /mnt/HC_Volume_107728252 | tail -1 | tr -d " %") \
$(( ($(date +%s) - $(stat -c %Y /opt/league/data/processed/soloq_games.parquet)) / 3600 ))"
    grep "fetched master" $log | tail -3 | sed -E "s/.* ([A-Z0-9]+): fetched master\+ ([0-9]+), diamond ([0-9]+), emerald ([0-9]+), platinum ([0-9]+).*/\1 \2 \3 \4 \5/"
    tail -1 $log | grep -iE "error|rejected|stopped" | cut -c1-120' 2>&1)
if [ $? -ne 0 ]; then
    printf '\e[31m[league server] unreachable: %s\e[0m\n' "$(echo "$out" | tail -1)"
    exit 1
fi
read -r state age disk ingest_age <<< "$(echo "$out" | head -1)"
total=$(echo "$out" | sed -n 2,4p | awk '{s += $2 + $3 + $4 + $5} END {print s}')
problem=$(echo "$out" | sed -n 5p)
msg="crawl $state, log ${age} min old, ${total} matches, volume ${disk}% full, ingest ${ingest_age} h old"
if [ "$state" != active ] || [ "$age" -gt 30 ] || [ "$disk" -gt 85 ] || [ "$ingest_age" -gt 30 ] || [ -n "$problem" ]; then
    printf '\e[31m[league server] %s %s\e[0m\n' "$msg" "$problem"
else
    printf '[league server] %s\n' "$msg"
fi
