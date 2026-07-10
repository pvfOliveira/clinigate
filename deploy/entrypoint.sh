#!/bin/sh
# Schema init is idempotent (DEFINE ... IF NOT EXISTS), so run it every boot,
# retrying until SurrealDB is reachable, then start the web UI.
set -e

ready=0
for i in $(seq 1 30); do
    if clinigate init >/dev/null 2>&1; then
        echo "schema ready"
        ready=1
        break
    fi
    echo "waiting for surrealdb ($i)..."
    sleep 2
done

if [ "$ready" -ne 1 ]; then
    echo "surrealdb unreachable after 30 attempts — refusing to serve" >&2
    exit 1
fi

exec clinigate serve --host 0.0.0.0 --port 8080
