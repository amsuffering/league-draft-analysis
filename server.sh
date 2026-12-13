#!/usr/bin/env bash
# Commands for the SoloQ crawl server (CLAUDE.md "SoloQ server"). Run from the project root.
#   ./server.sh status         systemd state + last log lines (./server_status.sh for the one-line check)
#   ./server.sh stop | start   the crawler (never `soloq stop` on the server: systemd would restart it)
#   ./server.sh push           copy tracked files to /opt/league and restart the crawler
#   ./server.sh pull           fetch soloq_games.parquet into data/processed/
#   ./server.sh ingest         run the daily ingest now
set -e
S=league-crawler
case "$1" in
    status) timeout 30 ssh $S 'systemctl status league-crawl --no-pager; tail -3 /opt/league/data/raw/soloq/crawl.log' ;;
    stop|start) timeout 30 ssh $S systemctl "$1" league-crawl ;;
    push) git ls-files | timeout 300 rsync -a --files-from=- ./ $S:/opt/league/ \
          && timeout 240 ssh $S 'chown -R crawler:crawler /opt/league && systemctl restart league-crawl' ;;
    pull) timeout 600 rsync -a $S:/opt/league/data/processed/soloq_games.parquet data/processed/ ;;
    ingest) timeout 30 ssh $S systemctl start league-ingest ;;
    *) sed -n 3,8p "$0"; exit 1 ;;
esac
