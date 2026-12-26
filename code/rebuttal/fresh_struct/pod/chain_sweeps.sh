#!/bin/bash
# Pod-side scheduling helper (operational only; no analysis setting lives here): wait until the capture stage has marked
# every model of a collection complete, then sweep (first model of Set A early, then everything in one stage); then check and pack.
#   VOL=/runpod-volume MW=27 setsid nohup bash $VOL/fs/repo/code/rebuttal/fresh_struct/pod/chain_sweeps.sh > $VOL/fs/logs/nohup_chainB.out 2>&1 &
# MW = --max-workers of the CPU lane (the pod's cgroup CPU quota minus the GPU-lane workers).
# If the capture process ends without the markers of a collection, that collection is skipped (logged), the rest goes on.
set -uo pipefail
VOL=${VOL:-/runpod-volume}
F=$VOL/fs
R=$F/repo/code/rebuttal/fresh_struct/pod/run_stage.sh
MW=${MW:-27}
log() { echo "$(date -u +%FT%TZ) chain_sweeps: $*"; }
wait_markers() {   # returns 1 if the capture process is gone and a marker is still missing
    for m in "$@"; do
        while [ ! -f "$F/state/$m.json" ]; do
            if ! pgrep -f "pod_driver.py.*--stage capture" > /dev/null; then
                [ -f "$F/state/$m.json" ] && break
                log "marker $m missing and no capture process running"; return 1
            fi
            sleep 60
        done
    done
    return 0
}
# 1) the first model as soon as its Set A captures are complete (the CPU would otherwise idle while the GPU captures);
# 2) once every capture is complete, ONE sweep stage over all collections and models, so that the GPU lane (h2lab+b4)
#    and the CPU lane (t6a, t6b, b6sub, norms128, qrow_budget, fastcfg) run independently (resume skips finished work).
FIRST=${FIRST:-llama}
if wait_markers "capture.setA.$FIRST"; then
    log "sweep setA $FIRST start"
    VOL=$VOL bash "$R" sweep --collection setA --model "$FIRST" --max-workers "$MW"; log "sweep setA $FIRST rc=$?"
fi
ALL="capture.setA.llama capture.setA.qwen capture.setA.mistral capture.setB.llama capture.setB.qwen capture.setB.mistral"
if wait_markers $ALL; then
    log "sweep all start"
    VOL=$VOL bash "$R" sweep --max-workers "$MW"; log "sweep all rc=$?"
else
    log "captures incomplete: sweeping only what is complete (--allow-missing)"
    VOL=$VOL bash "$R" sweep --max-workers "$MW" --allow-missing; log "sweep (partial) rc=$?"
fi
VOL=$VOL bash "$R" check; log "check rc=$?"
VOL=$VOL bash "$R" pack; log "pack rc=$?"
log "done"
