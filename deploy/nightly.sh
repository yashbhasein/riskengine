#!/usr/bin/env bash
# The evening job: fetch today's candles -> refresh the forecasts -> rebuild the risk snapshot and page.
# With SKIP_FETCH=1 it only recalculates from the candles already here (used after a code update).
# If a step fails the job stops there, and the API keeps serving the last good snapshot.
set -euo pipefail

MARKET="${MARKET:-NIFTY}"
LIVE=/data/live RUN=/data/run RISK=/data/risk POSITIONS=/data/positions.csv

log()  { echo "[nightly] $*"; }
fail() { log "FAILED: $*" >&2; exit 1; }

[ -n "${SKIP_FETCH:-}${UPSTOX_ACCESS_TOKEN:-}" ] || fail "UPSTOX_ACCESS_TOKEN is empty (set it in deploy/.env)"
[ -s "$POSITIONS" ] || fail "no holdings file: put it at deploy/data/positions.csv"
mkdir -p "$LIVE" "$RUN" "$RISK" 2>/dev/null || true
for d in /data "$LIVE" "$RUN" "$RISK"; do
  [ -w "$d" ] || fail "cannot write to $d: on the server run  sudo chown -R 1000:1000 deploy/data"
done

exec 9>/data/.nightly.lock
flock -n 9 || fail "another run is still going"

held=$(python - "$POSITIONS" <<'PY'
import sys
from volengine.holdings import read_source
print(",".join(sorted({p["symbol"] for p in read_source(sys.argv[1])})))
PY
) || fail "positions.csv could not be read"

fetch() { volengine live-fetch --broker upstox --live-dir "$LIVE" "$@"; }

if [ -z "${SKIP_FETCH:-}" ]; then
# The market instrument goes first: if even that fails, the token or the network is the problem.
log "fetching $MARKET"
fetch --symbols "$MARKET" || fail "could not fetch $MARKET: check the Upstox token and the network"

# NIFTYBEES is what the hedge is sized in, and stands in for the index if its data is late.
fetch --symbols NIFTYBEES || log "WARNING: could not fetch NIFTYBEES"

# Then the holdings (a newly bought stock has no file yet), then every stock already in the folder.
# One bad symbol must not stop the evening, so failures here are reported and the job goes on.
log "fetching holdings"
fetch --symbols "$held" || log "WARNING: some holdings could not be fetched, see above"
log "fetching the rest of the universe"
fetch || log "WARNING: some stocks could not be fetched, see above"
fi

# Live use needs data after the research cut-off, hence --unseal-holdout. Same output folder every
# night, so only new rows are parsed.
log "forecasting"
volengine run --data "$LIVE" --out "$RUN" --market-instrument "$MARKET" --unseal-holdout --workers "${WORKERS:-2}"

# No new candles is normal on a holiday, but on a trading day it means tonight's numbers are a day old.
last=$(python -c "import json; print(json.load(open('$RUN/run_manifest.json'))['calendar']['last'])")
[ "$last" = "$(date +%F)" ] || log "WARNING: the newest prices are from $last, not today (fine on a holiday)"

log "risk snapshot"
volengine risk-snapshot --run "$RUN" --positions "$POSITIONS" --market "$MARKET" \
  --out "$RISK/snapshot.json" --html "$RISK/risk.html"
log "done"
