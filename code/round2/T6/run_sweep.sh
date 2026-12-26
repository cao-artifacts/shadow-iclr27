#!/usr/bin/env bash
# T6 sweeps (round-2 Task 6). CPU only, 8 worker processes, test split, heads 0,1, windows quarter,late.
#   A = t6a_projected, float64 (S21 settings);  B = t6b_basis, float32 attention + float64 spectra (S22 settings).
# Usage: bash code/round2/T6/run_sweep.sh pilotA|pilotB|fullA|fullB
#   pilot*: a random sample of 160 test windows (80 per model, capsweep --sample-windows 160 --sample-seed 20260925).
# Resumable (--resume). Progress lines go to results/round2/T6/progress.log.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO"
source code/env.sh
export PYTHONDONTWRITEBYTECODE=1
CAP=<archive>/data/captures
GEO=<archive>/data/geometry_compact.npz
OUT="$REPO/results/round2/T6"
COMMON=(--captures "$CAP" --geometry "$GEO" --models llama,qwen --split test --heads 0,1 --windows quarter,late
        --device cpu --threads 8 --workers 8 --save-npz --resume --progress 20)
log() { echo "$(date -u +%FT%TZ) $*" >> "$OUT/progress.log"; }
case "${1:?pilotA|pilotB|fullA|fullB}" in
  pilotA) dir="$OUT/pilot/t6a"; mkdir -p "$dir"; log "pilotA start -> $dir"
          python3 code/anchor/capsweep.py sweep "${COMMON[@]}" --dtype float64 --sample-windows 160 --sample-seed 20260925 \
            --analyzer t6a=code/round2/T6/t6a_projected.py:analyze --out "$dir"
          log "pilotA done" ;;
  pilotB) dir="$OUT/pilot/t6b"; mkdir -p "$dir"; log "pilotB start -> $dir"
          OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
          python3 code/anchor/capsweep.py sweep "${COMMON[@]}" --dtype float32 --sample-windows 160 --sample-seed 20260925 \
            --analyzer t6b=code/round2/T6/t6b_basis.py:analyze --out "$dir"
          log "pilotB done" ;;
  fullA)  dir="$OUT/t6a"; mkdir -p "$dir"; log "fullA start -> $dir"
          python3 code/anchor/capsweep.py sweep "${COMMON[@]}" --dtype float64 \
            --analyzer t6a=code/round2/T6/t6a_projected.py:analyze --out "$dir"
          date -u +%FT%TZ > "$dir/DONE"; log "fullA done" ;;
  fullB)  dir="$OUT/t6b"; mkdir -p "$dir"; log "fullB start -> $dir"
          OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
          python3 code/anchor/capsweep.py sweep "${COMMON[@]}" --dtype float32 \
            --analyzer t6b=code/round2/T6/t6b_basis.py:analyze --out "$dir"
          date -u +%FT%TZ > "$dir/DONE"; log "fullB done" ;;
  *) echo "unknown stage $1" >&2; exit 2 ;;
esac
