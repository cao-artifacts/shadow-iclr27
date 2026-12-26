#!/bin/bash
# Round-1 plan step S32: download unit JSONs of given arm tags from a pod and verify them (runs locally).
#   bash fetch.sh <ssh port> <user@ip> <dest dir> <tag> [<tag> ...]
#     tag  arm file tag, e.g. fixed_drop_1-4_a4 (files <seq_id>.<tag>.json / .failed)
# On the pod: sha256 manifest of /runpod-volume/iclr_rank/s32/out/<run>/*.<tag>.{json,failed}; one tar stream;
# locally: unpack into <dest>/<run>/, sha256 -c against the pod manifest, JSON parse, per-run/tag counts.
set -euo pipefail
PORT=${1:?port}; HOST=${2:?host}; DEST=${3:?dest}; shift 3
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=30"
mkdir -p "$DEST"
PAT=""
for t in "$@"; do PAT="$PAT -name '*.$t.json' -o -name '*.$t.failed' -o"; done
PAT=${PAT% -o}
MAN="$DEST/manifest.$(echo "$HOST" | tr -c 'a-zA-Z0-9\n' '_').$(date -u +%H%M%S).sha256"
ssh $O -p "$PORT" "$HOST" "cd /runpod-volume/iclr_rank/s32/out && find . -type f \\( $PAT \\) | sort | xargs -r sha256sum" > "$MAN"
ssh $O -p "$PORT" "$HOST" "cd /runpod-volume/iclr_rank/s32/out && find . -type f \\( $PAT \\) | sort | tar -cf - -T -" | tar -xf - -C "$DEST"
(cd "$DEST" && sha256sum -c --quiet "$MAN") && echo "sha256 OK: $(wc -l < "$MAN") files ($MAN)"
python3 - "$DEST" "$MAN" "$@" <<'EOF'
import json, os, sys
dest, man, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
cnt, bad = {}, 0
for line in open(man):
    rel = line.split(None, 1)[1].strip()
    p = os.path.join(dest, rel)
    run = rel.split("/")[1]
    tag = os.path.basename(rel).split(".", 1)[1].rsplit(".", 1)[0]
    ext = rel.rsplit(".", 1)[1]
    cnt.setdefault((run, tag, ext), 0)
    cnt[(run, tag, ext)] += 1
    if ext == "json":
        try:
            json.load(open(p))
        except Exception as e:
            bad += 1
            print("JSON parse failed", rel, e)
for k in sorted(cnt):
    print(k, cnt[k])
print("json_parse_failures", bad)
sys.exit(1 if bad else 0)
EOF
