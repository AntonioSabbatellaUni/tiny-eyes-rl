#!/usr/bin/env bash
# Start/stop/status the local Wikipedia (Kiwix) env on the 2019 Mac.
# Only touches the container named tey-wiki-kiwix; never prunes or removes other containers.
#
#   scripts/v2/wiki_env.sh start | stop | status | url
#
# Remote host and paths are overridable through the environment.
set -euo pipefail

HOST="${TEY_WIKI_HOST:-100.82.143.17}"
REMOTE_USER_HOME_DIR="${TEY_WIKI_REMOTE_DIR:-tey-wiki}"   # relative to the remote $HOME
PORT="${TEY_WIKI_PORT:-8895}"
ZIM_NAME="${TEY_WIKI_ZIM:-wikipedia_en_top_maxi_2026-09.zim}"
IMAGE="ghcr.io/kiwix/kiwix-serve:latest"
NAME="tey-wiki-kiwix"
DOCKER="/usr/local/bin/docker"

remote() { ssh -o ConnectTimeout=8 "$HOST" "export PATH=/usr/local/bin:\$PATH; $1"; }

case "${1:-}" in
  start)
    remote "test -f ~/$REMOTE_USER_HOME_DIR/zim/$ZIM_NAME || { echo 'ZIM missing'; exit 1; }
      if $DOCKER ps --format '{{.Names}}' | grep -qx $NAME; then echo '$NAME already running'; exit 0; fi
      $DOCKER rm $NAME >/dev/null 2>&1 || true
      $DOCKER run -d --name $NAME --restart no -p ${PORT}:8080 \
        -v \$HOME/$REMOTE_USER_HOME_DIR/zim:/data:ro --entrypoint /usr/local/bin/kiwix-serve \
        $IMAGE --port=8080 /data/$ZIM_NAME"
    echo "started: http://$HOST:$PORT/"
    ;;
  stop)
    remote "$DOCKER stop $NAME >/dev/null 2>&1 && $DOCKER rm $NAME >/dev/null && echo stopped || echo 'not running'"
    ;;
  status)
    remote "$DOCKER ps -a --filter name=^$NAME\$ --format '{{.Names}} {{.Status}} {{.Ports}}'"
    curl -s -o /dev/null -m 10 -w "http %{http_code} http://$HOST:$PORT/\n" "http://$HOST:$PORT/" || true
    ;;
  url)
    echo "http://$HOST:$PORT/"
    ;;
  *)
    echo "usage: $0 start|stop|status|url" >&2
    exit 2
    ;;
esac
