#!/bin/sh
# What the container runs: app, record, update or login. Anything else is run as a command.
set -e
mkdir -p "$HOME" "$NILM_DATA" "$NILM_MODELS"

wait_for_login() {
    until [ -f "$HOME/.sense-nilm/auth.json" ]; do
        [ -n "$told" ] || echo "Waiting for a login. Run in this container: sh /app/deploy/start.sh login"
        told=1
        sleep 15
    done
}

case "$1" in
    app) shift; exec python -m nilm.app --host 0.0.0.0 "$@" ;;
    record) wait_for_login; exec python sense_logger.py record ;;
    update) wait_for_login; shift; exec python -m nilm.update --daily "$@" ;;
    login) exec python sense_logger.py login ;;
    *) exec "$@" ;;
esac
