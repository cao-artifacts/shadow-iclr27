#!/bin/bash
# Round-1 plan step S71: download and verify the pod results (runs LOCALLY).
#   bash code/round1/S71/fetch_results.sh <port> <ip> <scratch_dir>
# On the pod: tar s71/{out,regress/out,logs,prep} + per-file sha256 list; locally: verify the tar sha256,
# unpack into <scratch>, re-check every per-file sha256, parse every JSON, count units per (run, arm)
# (off0: 4 arms x 80, off25: 3 arms x 80, regress: 24) and require 0 .failed files; only then copy into
#   results/e2e_r3_offset/fd_llama3b_16k_off{0,25}/   results/round1/S71/regress/out/fd_llama3b_16k/
#   results/round1/S71/pod_logs/   results/round1/S71/pod_prep/
set -euo pipefail
PORT=${1:?port}; IP=${2:?ip}; SC=${3:?scratch}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=30 -o ConnectTimeout=20"
mkdir -p "$SC/fetch"
ssh $O -p "$PORT" root@"$IP" 'cd /runpod-volume/iclr_rank/s71 && find out regress/out logs prep -type f | sort > /tmp/s71.list && xargs -a /tmp/s71.list -d "\n" sha256sum > /tmp/s71_files.sha256 && tar -cf /tmp/s71_results.tar -T /tmp/s71.list && cp /tmp/s71_files.sha256 /tmp/s71_results.tar /runpod-volume/iclr_rank/ && sha256sum /tmp/s71_results.tar | cut -d" " -f1' > "$SC/fetch/tar.sha256.remote"
scp $O -P "$PORT" root@"$IP":/tmp/s71_results.tar root@"$IP":/tmp/s71_files.sha256 "$SC/fetch/"
[ "$(sha256sum "$SC/fetch/s71_results.tar" | cut -d' ' -f1)" = "$(cat "$SC/fetch/tar.sha256.remote")" ] || { echo "tar sha256 mismatch"; exit 1; }
rm_dir="$SC/fetch/x"; mkdir -p "$rm_dir"
tar -xf "$SC/fetch/s71_results.tar" -C "$rm_dir"
( cd "$rm_dir" && sha256sum -c --quiet "$SC/fetch/s71_files.sha256" )
python3 - "$rm_dir" <<'PY'
import glob, json, os, sys
from collections import Counter
d = sys.argv[1]
bad = []
for p in glob.glob(os.path.join(d, "**", "*.json"), recursive=True):
    try:
        json.load(open(p))
    except Exception as e:  # noqa: BLE001
        bad.append((p, str(e)))
c = Counter()
for p in glob.glob(os.path.join(d, "out", "*", "*.json")) + glob.glob(os.path.join(d, "regress", "out", "*", "*.json")):
    u = json.load(open(p))
    c[(os.path.relpath(os.path.dirname(p), d), u["arm"])] += 1
failed = glob.glob(os.path.join(d, "out", "*", "*.failed")) + glob.glob(os.path.join(d, "regress", "out", "*", "*.failed"))
want = {("out/fd_llama3b_16k_off0", a): 80 for a in ["exact", "fixed_mean_1/4@a4", "fixed_mean_1/4@prog4", "fixed_mean_1/4"]}
want.update({("out/fd_llama3b_16k_off25", a): 80 for a in ["exact", "fixed_mean_1/4@a4", "fixed_mean_1/4@prog4"]})
want.update({("regress/out/fd_llama3b_16k", a): 8 for a in ["exact", "fixed_mean_1/4@a4", "fixed_mean_1/4@prog4"]})
ok = not bad and not failed and dict(c) == want
print(json.dumps(dict(json_parse_errors=len(bad), failed=len(failed), counts={f"{k[0]}|{k[1]}": v for k, v in sorted(c.items())},
                      ok=ok), indent=1))
sys.exit(0 if ok else 1)
PY
mkdir -p "$REPO/results/e2e_r3_offset" "$REPO/results/round1/S71/regress/out" "$REPO/results/round1/S71/pod_logs" "$REPO/results/round1/S71/pod_prep"
cp -p "$rm_dir"/out/fd_llama3b_16k_off0 -r "$REPO/results/e2e_r3_offset/"
cp -p "$rm_dir"/out/fd_llama3b_16k_off25 -r "$REPO/results/e2e_r3_offset/"
cp -p -r "$rm_dir"/regress/out/fd_llama3b_16k "$REPO/results/round1/S71/regress/out/"
cp -p "$rm_dir"/logs/* "$REPO/results/round1/S71/pod_logs/"
cp -p "$rm_dir"/prep/* "$REPO/results/round1/S71/pod_prep/"
cp -p "$SC/fetch/s71_files.sha256" "$REPO/results/round1/S71/pod_files.sha256"
echo "tar sha256 $(cat "$SC/fetch/tar.sha256.remote")" > "$REPO/results/round1/S71/pod_tar.sha256"
echo FETCH_OK
