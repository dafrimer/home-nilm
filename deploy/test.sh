#!/bin/sh
# Checks an image the way a careful server runs it: no root, nothing writable but /state and /tmp.
#   sh deploy/test.sh home-nilm:test
set -eu
export MSYS_NO_PATHCONV=1  # Git Bash on Windows would rewrite /state
name="home-nilm-test-$$"
trap 'docker rm -f "$name" "$name-record" >/dev/null 2>&1 || true; docker volume rm "$name" >/dev/null 2>&1 || true' EXIT
safe="--read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges -v $name:/state"

extra=$(docker run --rm "$1" find /app -type f ! -name '*.py' ! -name '*.html' ! -name LICENSE ! -name CREDITS.md \
    ! -name pyproject.toml ! -name uv.lock ! -name start.sh ! -name house.example.toml)
[ -z "$extra" ] || { echo "Files that should not be in the image: $extra"; exit 1; }

docker run -d --name "$name" $safe "$1" app >/dev/null
docker run -d --name "$name-record" $safe "$1" record >/dev/null
for try in $(seq 30); do
    docker exec "$name" python -c "import urllib.request as u; print(u.urlopen('http://localhost:8765/api/status').read().decode())" 2>/dev/null && break
    [ "$try" -lt 30 ] || { docker logs "$name"; exit 1; }
    sleep 1
done
docker exec "$name" python -c "import urllib.request as u; assert b'<html' in u.urlopen('http://localhost:8765/').read()"
docker exec "$name" python -c "import torch, sense_history, sense_logger; from nilm import build, update, upkeep, ha; assert not torch.cuda.is_available(); print('torch', torch.__version__)"
docker exec "$name" sh -c 'test "$(id -u)" = 1000 && test -d /state/data && date'
docker logs "$name-record" 2>&1 | grep -q "Waiting for a login"
start=$(date +%s); docker stop "$name" >/dev/null; [ $(($(date +%s) - start)) -lt 9 ] || { echo "Slow to stop"; exit 1; }
echo "The image works."
