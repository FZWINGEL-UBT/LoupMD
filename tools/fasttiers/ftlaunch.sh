#!/usr/bin/env bash
# Colab A100 driver for ftjob.sh (plans/fast-tiers.md). Run in WSL from the folder that holds job/ (mk_job.sh).
#   ftlaunch.sh up                 new A100 VM $SESS, upload job/ as /content/w in <= 15 MB parts
#   ftlaunch.sh push FILE...       copy job/FILE onto the VM's /content/w/FILE
#   ftlaunch.sh start TAG [SCRIPT] start SCRIPT (default ftjob.sh) with TAG, detached
#   ftlaunch.sh watch TAG [INT] [MAX]   snapshot /content/w/out into results/ every INT s until out/TAG/DONE
#   ftlaunch.sh stop               stop the VM
set -u
H=$(pwd)
SESS=${SESS:-ft-a100-1}
C="$HOME/.local/bin/colab --auth adc"
retry() { local n=0; until timeout 600 "$@"; do n=$((n + 1)); [ $n -ge 5 ] && return 1; echo "retry $n: $*"; sleep 5; done; }
T=$(mktemp -d)
case "${1:-}" in
up)
    got=0
    for i in $(seq 1 12); do
        if timeout 600 $C new -s "$SESS" --gpu A100 > "$H/new_$SESS.log" 2>&1 || $C sessions 2>/dev/null | grep -q "^\[$SESS\]"; then
            got=1; break
        fi
        echo "$(date '+%T') new A100 attempt $i failed: $(tail -1 "$H/new_$SESS.log")"
        sleep 240
    done
    [ $got = 1 ] || { echo "no A100 VM"; exit 1; }
    echo "$(date '+%T') VM $SESS up"
    $C status -s "$SESS" 2>&1 | tail -2
    tar -czf "$T/w.tgz" -C "$H" --exclude='job/out' --exclude=__pycache__ --transform 's,^job,w,' job
    (cd "$T" && split -b 15M w.tgz part_ && sha256sum w.tgz > w.sha)
    ls -la "$T"/part_* | awk '{print $5, $9}'
    printf 'import os, shutil\nshutil.rmtree("/content/up", ignore_errors=True)\nos.makedirs("/content/up", exist_ok=True)\nprint("mk ok")\n' > "$T/mk.py"
    retry $C exec -s "$SESS" -f "$T/mk.py" || { echo "VM not reachable"; exit 2; }
    for p in "$T"/part_* "$T/w.sha"; do
        retry $C upload -s "$SESS" "$p" "/content/up/$(basename "$p")" > /dev/null || { echo "upload failed: $p"; exit 2; }
    done
    cat > "$T/unpack.py" <<'EOF'
import subprocess
sh = r'''set -e
cd /content/up
cat part_* > w.tgz
sha256sum -c w.sha
rm -rf /content/w && tar -xzf w.tgz -C /content
chmod +x /content/w/*.sh
echo unpacked
'''
r = subprocess.run(["bash", "-c", sh], capture_output=True, text=True)
print(r.stdout[-2000:], r.stderr[-2000:])
EOF
    retry $C exec -s "$SESS" -f "$T/unpack.py" | grep -v -E "Deprecation|Maxwell"
    ;;
push)
    shift
    for f in "$@"; do
        retry $C upload -s "$SESS" "$H/job/$f" "/content/w/$f" > /dev/null && echo "pushed $f" || { echo "push failed: $f"; exit 2; }
    done
    ;;
start)
    TAG=$2; SCR=${3:-ftjob.sh}
    cat > "$T/start.py" <<EOF
import subprocess, os
os.makedirs("/content/w/out", exist_ok=True)
log = open("/content/w/job_$TAG.log", "w")
subprocess.Popen(["bash", "/content/w/$SCR", "$TAG"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                 cwd="/content/w")
print("started $SCR $TAG")
EOF
    retry $C exec -s "$SESS" -f "$T/start.py" | grep -v -E "Deprecation|Maxwell"
    ;;
watch)
    TAG=$2; INT=${3:-600}; MAX=${4:-60}
    DEST=$H/results
    mkdir -p "$DEST"
    cat > "$T/snap.py" <<EOF
import os, subprocess
sh = ("cd /content/w && tar -czf /content/w/snap.tgz --exclude='*.ncu-rep' --exclude='*.nsys-rep' out job_*.log "
      "2>/dev/null; ls -la /content/w/snap.tgz | awk '{print \$5}'; "
      "nvidia-smi --query-gpu=utilization.gpu,memory.used,clocks.sm,power.draw --format=csv,noheader; "
      "tail -n 6 /content/w/out/$TAG/ftjob.log 2>/dev/null")
print(subprocess.run(["bash", "-c", sh], capture_output=True, text=True).stdout)
print("DONE" if os.path.exists("/content/w/out/$TAG/DONE") else "RUNNING")
EOF
    fails=0
    for i in $(seq 1 "$MAX"); do
        out=$(timeout 200 $C exec -s "$SESS" -f "$T/snap.py" 2>&1 | grep -v -E "Deprecation|Maxwell")
        if echo "$out" | grep -q -E "appears to be lost|No such session|not found"; then echo "$(date '+%T') VM LOST"; echo "$out" | tail -3; exit 2; fi
        if ! echo "$out" | grep -q -E "^(DONE|RUNNING)$"; then
            fails=$((fails + 1)); echo "$(date '+%T') poll failed ($fails)"; [ $fails -ge 6 ] && exit 3; sleep 30; continue
        fi
        fails=0
        if timeout 300 $C download -s "$SESS" /content/w/snap.tgz "$DEST/snap.tgz" > /dev/null 2>&1; then
            tar -xzf "$DEST/snap.tgz" -C "$DEST" 2>/dev/null && echo "$(date '+%T') snapshot $(stat -c %s "$DEST/snap.tgz") bytes"
        else
            echo "$(date '+%T') download failed"
        fi
        if echo "$out" | grep -q "^DONE$"; then echo "$out" | tail -9; echo "JOB DONE"; exit 0; fi
        echo "$out" | tail -8
        sleep "$INT"
    done
    echo "not done after $MAX polls"
    exit 1
    ;;
stop)
    timeout 300 $C stop -s "$SESS" 2>&1 | tail -1
    ;;
*)
    sed -n 2,8p "$0"; exit 1
    ;;
esac
