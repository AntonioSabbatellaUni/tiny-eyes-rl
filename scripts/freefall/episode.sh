#!/usr/bin/env bash
# episode.sh EPISODE - APP_PORT PATH BRAIN_PORT GOAL: one Freefall episode on its own virtual screen, model through the recorder
set -uo pipefail
if [ -z "${INNER:-}" ]; then exec env INNER=1 dbus-run-session -- "$0" "$@"; fi
EP=$1 PORT=$3 P=$4 BP=$5 GOAL=$6; O=/shared/out/$EP; mkdir $O || exit 9; T=$(mktemp -d); mkdir -p $T/home
trap 'kill $(jobs -p) 2>/dev/null; sleep .3; kill -9 $(jobs -p) 2>/dev/null; rm -rf $T' EXIT
Xvfb -displayfd 3 -screen 0 1280x1024x24 -nolisten tcp +extension COMPOSITE +extension RANDR 3>$T/display >/dev/null 2>&1 &
for _ in $(seq 60); do [ -s $T/display ] && break; sleep .05; done; export DISPLAY=:$(cat $T/display) XDG_SESSION_TYPE=x11 NO_AT_BRIDGE=0 HOME=$T/home
openbox >/dev/null 2>&1 & /usr/libexec/at-spi-bus-launcher --launch-immediately >/dev/null 2>&1 & sleep .5
dbus-send --session --dest=org.a11y.Bus --print-reply /org/a11y/bus org.freedesktop.DBus.Properties.Set string:org.a11y.Status string:IsEnabled variant:boolean:true >/dev/null 2>&1
SID=$(echo "$EP" | tr -cd 'a-zA-Z0-9')$RANDOM; CH=$(ls -d /home/u/.cache/ms-playwright/chromium-*/chrome-linux*/chrome | head -1)
$CH --no-sandbox --test-type --disable-infobars --force-renderer-accessibility --no-first-run --disable-gpu --disable-dev-shm-usage --user-data-dir=$T/prof --window-size=1280,1024 --window-position=0,0 "--app=http://localhost:$PORT$P?sid=$SID" >/dev/null 2>&1 & CP=$!
settled(){ local a b; a=$(curl -sf -m 5 "localhost:$PORT/go?sid=$SID"); for _ in $(seq 12); do sleep .7; b=$(curl -sf -m 5 "localhost:$PORT/go?sid=$SID"); [ -n "$b" ] && [ "$a" = "$b" ] && break; a=$b; done; printf %s "$b"; }
sleep 5; settled >$O/before.json; echo "$PORT $SID" >$O/session
export FREEFALL_SANDBOX=1 FREEFALL_OWNER_TOKEN=$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n') FREEFALL_OWNER_BRAIN=ws://127.0.0.1:$BP/v1/session FREEFALL_VLLM_BASE_URL=http://127.0.0.1:8000/$EP/v1
/home/u/brain/bin/freefall serve --provider vllm:deepseek-flash --decider local --config /shared/ff.toml --port $BP >$O/brain.log 2>&1 & sleep 3
s=$(date +%s); /home/u/ff/clients/target/release/freefall-linux --brain $FREEFALL_OWNER_BRAIN --mode drive --private pid:$CP --yes --seconds ${LIMIT:-230} --text "$GOAL" >$O/client.log 2>&1 & C=$!; echo $C >$O/client.pid; (sleep ${LIMIT:-240}; kill $C) 2>/dev/null & wait $C; echo "{\"exit\": $?, \"seconds\": $(( $(date +%s)-s ))}" >$O/end.json
settled >$O/after.json
