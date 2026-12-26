#!/bin/bash
# Pod-side scheduling helper (operational only; no analysis setting lives here). Runs ONE lane of the sweep stage as
# its own chain, so that the CPU analyzers and the GPU analyzers never wait for each other:
#   VOL=/runpod-volume MW=27 setsid nohup bash .../pod/chain_lanes.sh cpu "qwen mistral" t6a t6b b6sub norms128 qrow_budget fastcfg > $VOL/fs/logs/nohup_lane_cpu.out 2>&1 &
#   VOL=/runpod-volume MW=27 setsid nohup bash .../pod/chain_lanes.sh gpu "qwen mistral" h2lab b4 > $VOL/fs/logs/nohup_lane_gpu.out 2>&1 &
# arg 1: lane tag (cpu|gpu), for the log only
# arg 2: the Set A models still to sweep in this lane (Llama Set A was swept before); "-" = no Set A part
# env SKIP_B=1: no Set B part; FINAL=1: after this chain's work, wait until every other chain_lanes.sh has ended, then
# run check and pack
# rest : analyzers of this lane (pod_driver --analyzer filters; outputs of different lanes never overlap)
# Order: wait until no other sweep of these analyzers is running -> Set A (given models) -> wait for the Set B capture
# markers -> Set B (all models).
set -uo pipefail
VOL=${VOL:-/runpod-volume}
F=$VOL/fs
R=$F/repo/code/rebuttal/fresh_struct/pod/run_stage.sh
MW=${MW:-27}
LANE=$1; MODELS_A=$2; shift 2
AN=(); for a in "$@"; do AN+=(--analyzer "$a"); done
MA=(); for m in $MODELS_A; do MA+=(--model "$m"); done
log() { echo "$(date -u +%FT%TZ) chain_lanes[$LANE]: $*"; }
busy() {   # a capsweep process of one of this lane's analyzers is running
    for a in "$@"; do
        ps -eo args | awk -v a="--analyzer $a=" '!index($0, "awk") && index($0, "capsweep.py sweep") && index($0, a) {f=1} END {exit !f}' && return 0
    done
    return 1
}
[ "${NOWAIT:-0}" = 1 ] || while busy "$@"; do sleep 30; done   # NOWAIT=1: start at once (another collection)
if [ "$MODELS_A" != "-" ]; then
    log "Set A ($MODELS_A) start"
    VOL=$VOL bash "$R" sweep --collection setA "${MA[@]}" "${AN[@]}" --max-workers "$MW"; log "Set A rc=$?"
fi
if [ "${SKIP_B:-0}" = 1 ]; then log "done (Set B left to another chain)"; exit 0; fi
for m in llama qwen mistral; do
    while [ ! -f "$F/state/capture.setB.$m.json" ]; do
        ps -eo args | awk '!index($0, "awk") && index($0, "pod_driver.py") && index($0, "--stage capture") {f=1} END {exit !f}' || { log "no capture running and setB $m incomplete"; break; }
        sleep 60
    done
done
log "Set B start"
VOL=$VOL bash "$R" sweep --collection setB "${AN[@]}" --max-workers "$MW" --allow-missing; log "Set B rc=$?"
if [ "${FINAL:-0}" = 1 ]; then   # the chain started with FINAL=1 runs check + pack after every other lane chain has ended
    while ps -eo pid,args | awk -v me=$$ '$1 != me && !index($0, "awk") && !index($0, "bash -c") && index($0, "chain_lanes.sh") {f=1} END {exit !f}'; do sleep 30; done
    VOL=$VOL bash "$R" check; log "check rc=$?"
    VOL=$VOL bash "$R" pack; log "pack rc=$?"
fi
log "done"
