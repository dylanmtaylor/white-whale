#!/bin/bash
# Boot 1: WW env, production settings, default WW_GPUS (1,2). Run: env -u SHELLOPTS bash boot1.sh TAG
source /tmp/ww-val/scripts/common.sh
TAG=$1; cd $E
export WW_IMAGE=$TAG WW_BENCH_OUT=/tmp/ww-val/boot1
mkdir -p $WW_BENCH_OUT
source benchmarks/harness/lib.sh
fin() { trap - EXIT; cd $E; docker logs -t $SVC > $WW_BENCH_OUT/boot1.server.log 2>&1; server_down; restore_production
        sleep 5; docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep dsv41; echo "xid_after=$(xid_count)"; }
trap fin EXIT
echo "xid_before=$(xid_count)"
model-cli stop
t0=$(date +%s)
server_up WW_STEP_TIMING=1 WW_MOE_STATS=0 || { echo BOOT-FAILED; exit 1; }
echo "boot_s=$(( $(date +%s) - t0 ))"
export IMAGE_ID=$(docker image inspect "$WW_IMAGE" --format '{{.Id}}') XID_BEFORE=$(xid_count) BOOT_S=$(( $(date +%s) - t0 ))
echo "== checks"
docker exec $SVC env | grep -E '^CUDA_|^WW_|^DS4_|^NVIDIA_' | sort > $WW_BENCH_OUT/session.env
echo "container DS4_ names: $(grep -c '^DS4_' $WW_BENCH_OUT/session.env)"
echo "container WW_ names: $(grep -c '^WW_' $WW_BENCH_OUT/session.env)"
grep '^NVIDIA_VISIBLE' $WW_BENCH_OUT/session.env
docker inspect -f 'Runtime={{.HostConfig.Runtime}}' $SVC
echo "deprecation lines: $(docker logs $SVC 2>&1 | grep -c 'is deprecated\|both set and differ')"
echo "inference GPUs lines: $(docker logs $SVC 2>&1 | grep -c 'inference GPUs')"
docker logs $SVC 2>&1 | grep -m2 'White Whale'
H=(-H "Authorization: Bearer $API_KEY")
curl -s "${H[@]}" $BASE/metrics > $WW_BENCH_OUT/metrics0.json
python3 - $WW_BENCH_OUT/metrics0.json <<'PY'
import json,sys; m=json.load(open(sys.argv[1]))
print("metrics engine:", m.get("engine")); f=m.get("runtime_flags",{}).get("flags",{})
print("metrics runtime_flags:", len(f), "non-WW:", [k for k in f if not k.startswith("WW_")][:5])
print("metrics DS4_ substrings:", json.dumps(m).count("DS4_"))
PY
curl -s "${H[@]}" $BASE/admin/flags > $WW_BENCH_OUT/flags0.json
python3 -c "import json,sys; f=json.load(open('$WW_BENCH_OUT/flags0.json'))['flags']; print('admin/flags', len(f), 'non-WW:', [k for k in f if not k.startswith('WW_')])"
echo "POST DS4_SPLIT_ARGMAX=1 -> $(curl -s "${H[@]}" -H 'content-type: application/json' -d '{"set":{"DS4_SPLIT_ARGMAX":"1"}}' $BASE/admin/flags | python3 -c 'import json,sys; print(json.dumps(json.load(sys.stdin).get("applied")))')"
curl -s "${H[@]}" -X POST $BASE/admin/flags/reset >/dev/null
echo "after reset WW_SPLIT_ARGMAX=$(curl -s "${H[@]}" $BASE/admin/flags | python3 -c 'import json,sys; print(json.load(sys.stdin)["flags"].get("WW_SPLIT_ARGMAX"))') (boot: $(grep '^WW_SPLIT_ARGMAX' $WW_BENCH_OUT/session.env))"
gpu_check
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv > $WW_BENCH_OUT/nvsmi-apps.csv
echo "== arms"
python3 -I benchmarks/harness/warm_bracket.py plan --phases c6,c1,25k,needle C C > $WW_BENCH_OUT/plan.json || exit 1
python3 -I benchmarks/harness/warm_bracket.py run --backend docker --plan $WW_BENCH_OUT/plan.json \
  --out $WW_BENCH_OUT --prime cold --prefix-dir $WW_BENCH_OUT/prefix-scratch --base $BASE; rc=$?
echo "run rc=$rc"
python3 -I benchmarks/harness/warm_bracket.py report --out $WW_BENCH_OUT --image $TAG --no-gate
exit $rc
