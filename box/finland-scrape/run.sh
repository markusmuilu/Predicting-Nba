#!/bin/bash
# Daily: scrape the current season (and any missing finished season), upload to R2. Telegram note on failure.
# Cron 09:40 and 10:05 Helsinki time, before the Fly rebuild after 10:30. The second run only acts if the first failed.
cd "$(dirname "$0")"
export PATH=/home/jarvis/.nvm/versions/node/v22.23.2/bin:$PATH
today=$(TZ=Europe/Helsinki date +%F)
[ "$(cat state/ok 2>/dev/null)" = "$today" ] && exit 0
mkdir -p state
echo "=== $(date -Is)"
if timeout 1500 node scrape.mjs --all && timeout 300 node upload.mjs; then
  echo "$today" > state/ok
else
  [ "$(TZ=Europe/Helsinki date +%H)" -ge 10 ] && /home/jarvis/claude-runner/notify.sh "Suomen koripallo: tulossivujen haku tai R2-lataus epäonnistui tänään. Loki: ~/.local/share/finland-scrape/run.log"
  exit 1
fi
