#!/bin/bash
# Round-1 plan step S60: download the unit JSONs of one queue phase from a pod and verify them (runs locally).
#   bash fetch.sh <ssh port> <user@ip> <phase> <dest dir>
#     phase  gate | regress | main | ours  (pod dir /runpod-volume/iclr_rank/s60/out/<phase>/<run>/)
# On the pod: sha256 manifest of every *.json / *.failed of the phase, one tar stream; locally: unpack into
# <dest>/<run>/, sha256 -c against the pod manifest, JSON parse, per-(run, arm tag, ext) counts,
# validation.passed count.  Exit 1 on any mismatch or parse failure.  Existing files with the same name are
# overwritten only if identical (tar --keep-old-files would refuse; we compare first).
set -euo pipefail
PORT=${1:?port}; HOST=${2:?host}; PHASE=${3:?phase}; DEST=${4:?dest}
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=30"
R=/runpod-volume/iclr_rank/s60/out/$PHASE
mkdir -p "$DEST"
DEST=$(cd "$DEST" && pwd)
MAN="$DEST/manifest.$PHASE.$(echo "$HOST" | tr -c 'A-Za-z0-9\n' '_').$(date -u +%H%M%S).sha256"
ssh $O -p "$PORT" "$HOST" "cd $R && find . -type f \\( -name '*.json' -o -name '*.failed' \\) | sort | xargs -r sha256sum" > "$MAN"
TMP=$(mktemp -d "$DEST/.fetch.XXXXXX")
ssh $O -p "$PORT" "$HOST" "cd $R && find . -type f \\( -name '*.json' -o -name '*.failed' \\) | sort | tar -cf - -T -" | tar -xf - -C "$TMP"
(cd "$TMP" && sha256sum -c --quiet "$MAN") || { echo "sha256 MISMATCH ($MAN)"; exit 1; }
# move into DEST; refuse to overwrite a different existing file
python3 - "$TMP" "$DEST" <<'EOF'
import filecmp, os, shutil, sys
tmp, dest = sys.argv[1], sys.argv[2]
clash = 0
for root, _, files in os.walk(tmp):
    for f in files:
        src = os.path.join(root, f)
        dst = os.path.join(dest, os.path.relpath(src, tmp))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst):
            if not filecmp.cmp(src, dst, shallow=False):
                print("CLASH (kept existing)", dst); clash += 1
            continue
        shutil.move(src, dst)
shutil.rmtree(tmp)
sys.exit(1 if clash else 0)
EOF
echo "sha256 OK: $(wc -l < "$MAN") files ($MAN)"
python3 - "$DEST" "$MAN" <<'EOF'
import json, os, sys
dest, man = sys.argv[1], sys.argv[2]
cnt, bad, passed = {}, 0, {}
for line in open(man):
    rel = line.split(None, 1)[1].strip()
    p = os.path.join(dest, rel)
    run = rel.split("/")[1]
    tag = os.path.basename(rel).split(".", 1)[1].rsplit(".", 1)[0]
    ext = rel.rsplit(".", 1)[1]
    cnt[(run, tag, ext)] = cnt.get((run, tag, ext), 0) + 1
    if ext == "json":
        try:
            u = json.load(open(p))
            passed[(run, tag)] = passed.get((run, tag), 0) + int(bool((u.get("validation") or {}).get("passed")))
        except Exception as e:
            bad += 1
            print("JSON parse failed", rel, e)
for k in sorted(cnt):
    print(k, cnt[k], "validation.passed", passed.get(k[:2]) if k[2] == "json" else "")
print("json_parse_failures", bad)
sys.exit(1 if bad else 0)
EOF
