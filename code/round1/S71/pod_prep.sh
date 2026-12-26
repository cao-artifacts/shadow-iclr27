#!/bin/bash
# Round-1 plan step S71: checks on the pod before the first unit (runs ON THE POD after pod_setup.sh).
#   bash pod_prep.sh
# (1) sha256 of the flattened run code (/runpod-volume/h2e2e/code) against the S71 binding
#     (anchor_gate_r3.py, fd_anchor_run_r3.py, fulldepth.py, fulldepth_models.py);
# (2) sha256 of every variant .npy against its workload_manifest.json;
# (3) the variant builder in --check-only mode with the pod's pinned tokenizer snapshot and transformers 4.57.6
#     (rebuilds both variants in memory and compares with the uploaded files);
# (4) the regression input base (8 original Llama inputs, symlinks; make_subset_base.py from S19).
# Writes s71/prep/prep.json and exits non-zero on any mismatch.
set -uo pipefail
B=/runpod-volume/iclr_rank
S=$B/s71
export PATH=/workspace/envs/compress/bin:$PATH HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false
mkdir -p "$S/prep"
python - "$B" "$S/prep/prep_sha.json" <<'PY'
import hashlib, json, os, sys
B, out = sys.argv[1], sys.argv[2]
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
bind = json.load(open(os.path.join(B, 'results/e2e_r3_offset/PLAN.json')))['binding']['sha256']
res, ok = {}, True
for k in ('anchor_gate_r3.py', 'fd_anchor_run_r3.py', 'fulldepth.py', 'fulldepth_models.py'):
    got = sha(os.path.join('/runpod-volume/h2e2e/code', k))
    res[k] = dict(want=bind[k]['sha256'], got=got, ok=got == bind[k]['sha256']); ok &= res[k]['ok']
for r in (0, 25):
    d = os.path.join(B, 'data/wl', f'fd_llama3b_16k_off{r}')
    wm = json.load(open(os.path.join(d, 'workload_manifest.json')))['files']
    bad = [f for f, h in wm.items() if sha(os.path.join(d, f)) != h]
    res[f'off{r}_npy'] = dict(n=len(wm), bad=bad, ok=not bad); ok &= not bad
    for k in ('meta.json', 'variant_manifest.json', 'workload_manifest.json'):
        got = sha(os.path.join(d, k)); want = bind[f'off{r}/{k}']['sha256']
        res[f'off{r}/{k}'] = dict(want=want, got=got, ok=got == want); ok &= got == want
res['all_ok'] = bool(ok)
json.dump(res, open(out, 'w'), indent=1)
print('prep sha all_ok', ok)
sys.exit(0 if ok else 1)
PY
rc1=$?
TOK=$(ls -d /workspace/hf/hub/models--unsloth--Llama-3.2-3B/snapshots/d4446454d87d51aa42e1fb174f25acc5f8762331)
( cd "$B" && PYTHONPATH="$B/code/anchor:$B/code/main_campaign/code" python code/tools/build_offset_variants.py \
    --run fd_llama3b_16k --targets 0,25 --tokenizer "$TOK" --src-root "$B/data/wl" --out-root "$B/data/wl" \
    --check-only > "$S/prep/builder_check_tf4576.log" 2>&1 )
rc2=$?
python "$B/code/round1/S19/make_subset_base.py" --selection "$B/code/round1/S71/regress_selection.json" \
    --src /runpod-volume/h2e2e/exp --base "$S/regress_base" > "$S/prep/regress_base.log" 2>&1
rc3=$?
echo "{\"sha_rc\": $rc1, \"builder_check_rc\": $rc2, \"regress_base_rc\": $rc3}" > "$S/prep/rc.json"
cat "$S/prep/rc.json"; tail -3 "$S/prep/builder_check_tf4576.log"
[ $rc1 = 0 ] && [ $rc2 = 0 ] && [ $rc3 = 0 ]
