#!/usr/bin/env bash
# Install the newest main if its tests passed on GitHub. If anything fails, the old version stays or comes back.
#   FORCE=1       retry a version that failed before
#   REMOTE=<url>  fetch from somewhere else, and SKIP_TESTS=1: do not ask GitHub (both only for trying this script)
set -euo pipefail

REPO="$HOME/riskengine" STATE="$HOME/riskengine-update"
log() { echo "[update] $*"; }

tests_passed() {                       # waits up to 10 minutes for the "tests" check of commit $1
  local url="https://api.github.com/repos/yashbhasein/riskengine/commits/$1/check-runs?check_name=tests" r
  for _ in $(seq 20); do
    r=$(curl -fsS --max-time 20 "$url" | python3 -I -c '
import json, sys
runs = [c for c in json.load(sys.stdin)["check_runs"] if c["app"]["slug"] == "github-actions"]
print(runs[0]["conclusion"] or "pending" if runs else "pending")') || r=pending
    case "$r" in success) return 0 ;; pending) sleep 30 ;; *) log "tests: $r"; return 1 ;; esac
  done
  log "tests: no result after 10 minutes"; return 2
}

page_ok() {                            # $1 = container; asks it for the page and the numbers
  for _ in $(seq 20); do
    docker exec "$1" python -c '
import urllib.request as u
for p in ("/", "/api/risk"):
    assert u.urlopen("http://localhost:8766" + p, timeout=10).status == 200' 2>/dev/null && return 0
    sleep 1
  done
  return 1
}

main() {
  mkdir -p "$STATE/signal"
  exec 8>"$STATE/lock"; flock 8
  rm -f "$STATE/signal/requested"
  cd "$REPO"
  local old new
  old=$(git rev-parse HEAD)
  git fetch -q "${REMOTE:-origin}" main; new=$(git rev-parse FETCH_HEAD)
  [ "$new" != "$old" ] || { log "up to date (${old:0:7})"; exit 0; }
  if [ "$new" = "$(cat "$STATE/failed" 2>/dev/null)" ] && [ -z "${FORCE:-}" ]; then
    log "${new:0:7} failed before, waiting for a newer version"; exit 0
  fi
  give_up() { echo "$new" > "$STATE/failed"; log "FAILED: $*. Still running ${old:0:7}" >&2; exit 1; }
  [ -z "$(git status --porcelain -uno)" ] || give_up "files in $REPO were edited by hand"
  git merge-base --is-ancestor "$old" "$new" || give_up "main was rewritten; update by hand"

  log "${old:0:7} -> ${new:0:7}"
  if [ -z "${SKIP_TESTS:-}" ]; then
    local rc=0; tests_passed "$new" || rc=$?
    [ $rc != 2 ] || exit 1             # no answer yet is not the version's fault: try again next time
    [ $rc = 0 ] || give_up "the tests did not pass"
  fi

  # Build and try the new version beside the running one, without network and without write access.
  tmp=$(mktemp -d); trap 'rm -rf "$tmp"; docker rm -f riskengine-candidate >/dev/null 2>&1 || true' EXIT
  git archive "$new" | tar -x -C "$tmp"
  docker build -q --build-arg VERSION="${new:0:7}" -t riskengine:candidate "$tmp" >/dev/null || give_up "the build failed"
  docker rm -f riskengine-candidate >/dev/null 2>&1 || true
  docker run -d --name riskengine-candidate --network none -v "$REPO/deploy/data/risk:/data/risk:ro" \
    riskengine:candidate >/dev/null || give_up "the new version does not start"
  page_ok riskengine-candidate || give_up "the new version does not serve the page"

  # Switch over, once no nightly run is busy.
  cd deploy
  if [ -e data/.nightly.lock ]; then flock -w 3600 data/.nightly.lock true || give_up "a nightly run never ended"; fi
  rm -rf "$STATE/risk"; cp -a data/risk "$STATE/risk"
  docker tag riskengine:latest riskengine:previous
  back() {
    log "putting ${old:0:7} back"
    docker tag riskengine:previous riskengine:latest
    git reset -q --hard "$old"
    cp -a "$STATE/risk/." data/risk/
    docker compose up -d --no-build api >/dev/null 2>&1
    page_ok riskengine-api-1 || log "FAILED: the old version does not answer either"
    give_up "$*"
  }
  docker tag riskengine:candidate riskengine:latest
  git merge -q --ff-only "$new" || back "the files could not be updated"
  docker compose up -d --no-build api >/dev/null 2>&1 || back "the API did not start"
  log "recalculating"
  docker compose run --rm -T -e SKIP_FETCH=1 nightly </dev/null || back "the recalculation failed"
  page_ok riskengine-api-1 || back "the page does not load"
  rm -f "$STATE/failed"
  docker image prune -f >/dev/null
  log "done: now running ${new:0:7}"
}

main "$@"; exit                        # read completely before running: an update replaces this file
