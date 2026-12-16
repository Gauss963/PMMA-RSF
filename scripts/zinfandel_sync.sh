#!/bin/bash
# Pull finished zinfandel GPU events to the local disk and free space on zinfandel.
#
# Every INTERVAL seconds: each completed event (evN/status.json says "completed") is
# rsynced to LOCAL/<run>/evN and its simulation.h5 is checked by SHA-256 against the
# remote copy. The remote simulation.h5 is deleted only once it is verified locally and
# no longer needed as a restart source: event N+1 has completed, or the run is marked
# complete (RUN_DIR/complete, written by the job after its last event). Small files
# (inputs, stats, status) stay on zinfandel.
#
# Usage: nohup caffeinate -i scripts/zinfandel_sync.sh >> /Volumes/Gauss-T7/tatva/runs/zinfandel-sync.log 2>&1 &
set -uo pipefail
REMOTE=${REMOTE:-zinfandel.ncree.org}
REMOTE_RUNS=${REMOTE_RUNS:-PMMA-LSW-GPU/runs}
LOCAL=${LOCAL:-/Volumes/Gauss-T7/tatva/runs}  # one folder per run: runs/TSxxxx/evN
INTERVAL=${INTERVAL:-600}
SSH_OPTS="-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
ssh_() { ssh -n $SSH_OPTS "$REMOTE" "$@"; }  # a dead link ends the call instead of hanging
log() { echo "$(date '+%F %T') $*"; }

sync_once() {
  [[ -d "$(dirname "$LOCAL")" ]] || { log "local disk missing; skip"; return; }
  mkdir -p "$LOCAL"
  # One line per completed event: run event next_completed run_complete
  local listing
  listing=$(ssh_ "cd $REMOTE_RUNS 2>/dev/null || exit 0
    for s in */ev*/status.json; do
      [ -f \"\$s\" ] || continue
      grep -q '\"completed\"' \"\$s\" || continue
      d=\${s%/status.json}; run=\${d%%/*}; e=\${d##*/ev}
      next=0; grep -qs '\"completed\"' \"\$run/ev\$((e + 1))/status.json\" && next=1
      done_=0; [ -f \"\$run/complete\" ] && done_=1
      echo \"\$run \$e \$next \$done_\"
    done") || { log "ssh listing failed"; return; }
  while read -r run e next done_ <&3; do
    [[ -n "$run" ]] || continue
    local rdir="$REMOTE_RUNS/$run/ev$e" ldir="$LOCAL/$run/ev$e"
    if [[ ! -f "$ldir/.verified" ]]; then
      mkdir -p "$ldir"
      rsync -a --partial -e "ssh $SSH_OPTS" "$REMOTE:$rdir/" "$ldir/" \
        && rsync -a -e "ssh $SSH_OPTS" "$REMOTE:$REMOTE_RUNS/$run/ev$e.toml" "$LOCAL/$run/" \
        || { log "$run ev$e rsync failed"; continue; }
      local rsum lsum
      rsum=$(ssh_ "sha256sum $rdir/data/simulation.h5 2>/dev/null" | cut -d' ' -f1)
      lsum=$(shasum -a 256 "$ldir/data/simulation.h5" 2>/dev/null | cut -d' ' -f1)
      if [[ -n "$rsum" && "$rsum" == "$lsum" ]]; then
        echo "$lsum" > "$ldir/.verified"; log "$run ev$e pulled and verified"
      elif [[ -z "$rsum" && -f "$ldir/data/simulation.h5" ]]; then
        log "$run ev$e: remote h5 already gone, local copy kept"
      else
        log "$run ev$e checksum mismatch ($rsum vs $lsum); will retry"; continue
      fi
    fi
    if [[ -f "$ldir/.verified" && ( "$next" == 1 || "$done_" == 1 ) ]]; then
      if ssh_ "test -f $rdir/data/simulation.h5"; then
        ssh_ "rm -f $rdir/data/simulation.h5" && log "$run ev$e remote h5 removed"
      fi
    fi
  done 3<<< "$listing"
  log "remote $(ssh_ 'df -h ~ | tail -1' 2>/dev/null)"
}

while true; do
  sync_once
  [[ "${ONCE:-0}" == 1 ]] && break
  sleep "$INTERVAL"
done
