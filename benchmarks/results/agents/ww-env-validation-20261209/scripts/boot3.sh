#!/bin/bash
# Boot 3/4: harness boot with WW_GPUS=$2, image $1, label $3, prefix tier $4 (empty = cold), extra env (KEY=VAL ...) after.
# Positive boots run plan C with PHASES=25k; negative boots (NEG=1) expect a refusal.
source /tmp/ww-val/scripts/common.sh
TAG=$1; G=$2; L=$3; PFX=$4; shift 4; cd $E
for kv in "$@"; do export "$kv"; done
export WW_IMAGE=$TAG WW_BENCH_OUT=/tmp/ww-val/$L WW_GPUS=$G; mkdir -p $WW_BENCH_OUT
source benchmarks/harness/lib.sh
fin() { trap - EXIT; cd $E; [ -n "${SP:-}" ] && kill $SP 2>/dev/null; docker logs -t $SVC > $WW_BENCH_OUT/$L.server.log 2>&1; server_down; restore_production
        sleep 5; docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep dsv41; echo "xid_after=$(xid_count)"; }
trap fin EXIT
echo "xid_before=$(xid_count) WW_GPUS=$G"
model-cli stop
uu0=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader > $WW_BENCH_OUT/gpu0-before.txt
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader > $WW_BENCH_OUT/apps-before.txt
( while true; do date +%T.%N | cut -c1-12; nvidia-smi --query-compute-apps=pid,gpu_uuid,process_name,used_memory --format=csv,noheader; nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader; sleep 0.5; done > $WW_BENCH_OUT/apps-samples.txt ) & SP=$!
t0=$(date +%s)
if [ "${NEG:-0}" = 1 ]; then
  if server_up WW_STEP_TIMING=1 WW_MOE_STATS=0; then echo "NEG FAIL: server came up"; exit 1; fi
  echo "exited after $(( $(date +%s) - t0 )) s"
  docker inspect -f 'ExitCode={{.State.ExitCode}} Status={{.State.Status}} NVIDIA={{range .Config.Env}}{{if eq (index (split . "=") 0) "NVIDIA_VISIBLE_DEVICES"}}{{.}}{{end}}{{end}}' $SVC
  docker logs $SVC 2>&1 | grep -n 'inference GPUs\|exactly\|error\|panic' | head -5
  docker logs $SVC 2>&1 | tail -3
  sleep 2; kill $SP; SP=
  echo "engine-like processes seen on GPU0 during attempt (excluding pre-existing pids):"
  pre=$(cut -d, -f1 $WW_BENCH_OUT/apps-before.txt | tr '\n' '|' | sed 's/|$//')
  grep "$uu0" $WW_BENCH_OUT/apps-samples.txt | grep -vE "^($pre)," | sort -u | head
  echo "GPU0 memory.used before: $(cat $WW_BENCH_OUT/gpu0-before.txt); samples range: $(grep -E '^[0-9]+ MiB' $WW_BENCH_OUT/apps-samples.txt | sort -n | sed -n '1p;$p' | tr '\n' ' ')"
  echo "apps now: "; nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv
  exit 0
fi
server_up WW_STEP_TIMING=1 WW_MOE_STATS=0 || { echo BOOT-FAILED; docker logs $SVC 2>&1 | tail -20; exit 1; }
echo "boot_s=$(( $(date +%s) - t0 ))"; kill $SP; SP=
export IMAGE_ID=$(docker image inspect "$WW_IMAGE" --format '{{.Id}}') XID_BEFORE=$(xid_count) BOOT_S=$(( $(date +%s) - t0 ))
docker exec $SVC env | grep -E '^CUDA_|^WW_|^DS4_|^NVIDIA_' | sort > $WW_BENCH_OUT/session.env
grep '^NVIDIA_VISIBLE' $WW_BENCH_OUT/session.env
docker inspect -f 'Runtime={{.HostConfig.Runtime}} Mounts={{range .Mounts}}{{.Source}}:{{.Destination}} {{end}}' $SVC
echo "DS4_ names: $(grep -c '^DS4_' $WW_BENCH_OUT/session.env) deprecation lines: $(docker logs $SVC 2>&1 | grep -c 'is deprecated') inference-GPU lines: $(docker logs $SVC 2>&1 | grep -c 'inference GPUs')"
[ -n "${LDD:-}" ] && { docker exec $SVC ls /usr/local/cuda/lib64; docker exec $SVC sh -c 'ldd /usr/local/bin/ds4-flash-rs | grep -E "cuda|cublas"'; }
H=(-H "Authorization: Bearer $API_KEY")
curl -s "${H[@]}" $BASE/metrics | python3 -c 'import json,sys; m=json.load(sys.stdin); print("metrics engine:", m.get("engine"), "keys:", len(m))'
gpu_check
P=${PFX:-$WW_BENCH_OUT/prefix-scratch}; [ -n "$PFX" ] && rm -rf "$PFX/live"
python3 -I benchmarks/harness/warm_bracket.py plan --phases 25k C > $WW_BENCH_OUT/plan.json || exit 1
python3 -I benchmarks/harness/warm_bracket.py run --backend docker --plan $WW_BENCH_OUT/plan.json \
  --out $WW_BENCH_OUT --prime $([ -n "$PFX" ] && echo warm || echo cold) --prefix-dir $P --base $BASE; rc=$?
echo "run rc=$rc"
python3 -I benchmarks/harness/warm_bracket.py report --out $WW_BENCH_OUT --image $TAG --no-gate
exit $rc
