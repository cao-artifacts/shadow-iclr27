#!/bin/bash
# Round-1 plan step S55: end-to-end runs at 32K/64K on the pod (inside tmux).
#   bash pod_run_s55.sh <stages> <run>[,<run>...] [shard] [nshards]
#     stages   comma list of: exact, select, quarter, abs   (in this order when given together)
#       exact    exact arm (teacher-force gold) on every input of the run (S16: 3 tasks x 40)
#       select   exact gate -> selection JSON (select_units.py) -> subset base (S19 make_subset_base.py)
#       quarter  fixed_mean_1/4@a4 on the selected inputs  (primary arm, N/4 look-ahead, zero-order remainder)
#       abs      fixed_abs_4096@a4 on the selected inputs  (fixed exact budget m = min(4096, s_b))
#     shard/nshards  static unit sharding of the runner (quarter/abs only; default 0/1)
# Layout on the pod (all under /runpod-volume/s55): code/ (flattened r3 runner + gate + fulldepth*),
# data/wl/<run>/ (uploaded S16 inputs, sha-checked), sel/<run>.json, base_sel/wl/<run>/ (symlinks),
# out/<run>/<seq>.<arm>.json (units), logs/<tag>.log, logs/status (START/EXIT lines), logs/<tag>.done.
set -uo pipefail
STAGES=${1:?stages}; RUNS=${2:?runs}; SHARD=${3:-0}; NSH=${4:-1}
S=/runpod-volume/s55
C=$S/code
export PATH=/workspace/envs/compress/bin:$PATH HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p "$S/logs" "$S/sel" "$S/out"
cd "$C"
st() { echo "$1 $2 $(date -u +%FT%TZ)" >> "$S/logs/status"; }
for RUN in ${RUNS//,/ }; do
  for STG in ${STAGES//,/ }; do
    TAG="$RUN.$STG.s${SHARD}of${NSH}"
    st START "$TAG"
    case "$STG" in
      exact)
        python fd_anchor_run_r3.py --base "$S/data" --run "$RUN" --out "$S/out/$RUN" --arms exact \
            --teacher-force gold --device cuda > "$S/logs/$TAG.log" 2>&1 ;;
      select)
        { python select_units.py --exact-dir "$S/out/$RUN" --run "$RUN" --out "$S/sel/$RUN.json" &&
          python make_subset_base.py --selection "$S/sel/$RUN.json" --src "$S/data" --base "$S/base_sel"; } \
            > "$S/logs/$TAG.log" 2>&1 ;;
      quarter|abs)
        ARM='fixed_mean_1/4@a4'; [ "$STG" = abs ] && ARM='fixed_abs_4096@a4'
        python fd_anchor_run_r3.py --base "$S/base_sel" --run "$RUN" --out "$S/out/$RUN" --arms "$ARM" \
            --teacher-force gold --device cuda --shard "$SHARD" --nshards "$NSH" > "$S/logs/$TAG.log" 2>&1 ;;
      *) echo "unknown stage $STG" >> "$S/logs/status"; false ;;
    esac
    rc=$?
    st "EXIT rc=$rc" "$TAG"
    touch "$S/logs/$TAG.done"
  done
done
st ALLDONE "$STAGES/$RUNS/s${SHARD}of${NSH}"
