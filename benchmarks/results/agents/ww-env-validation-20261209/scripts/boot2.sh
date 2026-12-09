#!/bin/bash
# Boot 2: legacy DS4_ env reaching the container (reverse-converted compose files + production.ds4.env). Same image.
source /tmp/ww-val/scripts/common.sh
TAG=$1; PFX=$2; cd $E
export WW_BENCH_OUT=/tmp/ww-val/boot2; mkdir -p $WW_BENCH_OUT
for f in compose.yml deploy/profiles/tp2-prefill.yml benchmarks/harness/override.yml; do
  python3 tools/env_rename.py --reverse $f > ${f%.yml}.ds4.yml; done
DC=(docker compose --env-file $HOME/llm/models/.env -f compose.ds4.yml -f deploy/profiles/tp2-prefill.ds4.yml \
    -f benchmarks/harness/override.ds4.yml)
source benchmarks/harness/lib.sh; load_key
fin() { trap - EXIT; cd $E; docker logs -t $SVC > $WW_BENCH_OUT/boot2.server.log 2>&1; "${DC[@]}" down --timeout 240 >/dev/null 2>&1
        rm -f compose.ds4.yml deploy/profiles/tp2-prefill.ds4.yml benchmarks/harness/override.ds4.yml; restore_production
        sleep 5; docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep dsv41; echo "xid_after=$(xid_count)"; }
trap fin EXIT
echo "xid_before=$(xid_count)"
model-cli stop
set -a; . tests/fixtures/production.ds4.env; set +a
export DS4_TP2_IMAGE=$TAG DS4_HOST_PREFIX_DIR=$PFX DS4_PLANS_DIR=$PWD/plans \
       DS4_RUN_UID=$(id -u) DS4_RUN_GID=$(id -g) DS4_STEP_TIMING=1 DS4_MOE_STATS=0
echo "shell WW_ exports: $(env | grep -c '^WW_')"
rm -rf "$PFX/live"
t0=$(date +%s)
"${DC[@]}" up --no-build -d > $WW_BENCH_OUT/compose-up.log 2>&1 || { echo COMPOSE-UP-FAILED; exit 1; }
until docker logs $SVC 2>&1 | grep -q '^serving'; do
  docker ps -q -f name=$SVC | grep -q . || { echo "boot failed"; exit 1; }; sleep 5; done
echo "boot_s=$(( $(date +%s) - t0 ))"
export WW_IMAGE=$TAG IMAGE_ID=$(docker image inspect "$TAG" --format '{{.Id}}') XID_BEFORE=$(xid_count) BOOT_S=$(( $(date +%s) - t0 ))
docker exec $SVC env | grep -E '^CUDA_|^WW_|^DS4_|^NVIDIA_' | sort > $WW_BENCH_OUT/session.env
N=$(grep -c '^DS4_' $WW_BENCH_OUT/session.env)
echo "container WW_ names: $(grep -c '^WW_' $WW_BENCH_OUT/session.env)  DS4_ names: $N"
grep '^NVIDIA_VISIBLE' $WW_BENCH_OUT/session.env
echo "deprecation lines: $(docker logs $SVC 2>&1 | grep -c 'is deprecated, use WW_')"
echo "both-set lines: $(docker logs $SVC 2>&1 | grep -c 'both set and differ')"
echo "duplicate deprecation lines: $(docker logs $SVC 2>&1 | grep 'is deprecated' | sort | uniq -d | wc -l)"
comm -3 <(grep '^DS4_' $WW_BENCH_OUT/session.env | cut -d= -f1 | sort) <(docker logs $SVC 2>&1 | grep -o 'env: DS4_[A-Z0-9_]* is deprecated' | awk '{print $2}' | sort) | head -5
H=(-H "Authorization: Bearer $API_KEY")
python3 -c "import json,sys; f=json.load(sys.stdin)['flags']; print('admin/flags', len(f), 'non-WW:', [k for k in f if not k.startswith('WW_')])" < <(curl -s "${H[@]}" $BASE/admin/flags)
curl -s "${H[@]}" $BASE/admin/flags > $WW_BENCH_OUT/flags0.json
gpu_check
python3 -I benchmarks/harness/warm_bracket.py plan --phases c6,c1,25k,needle C > $WW_BENCH_OUT/plan.json || exit 1
python3 -I benchmarks/harness/warm_bracket.py run --backend docker --plan $WW_BENCH_OUT/plan.json \
  --out $WW_BENCH_OUT --prime warm --prefix-dir $PFX --base $BASE; rc=$?
echo "run rc=$rc"
python3 -I benchmarks/harness/warm_bracket.py report --out $WW_BENCH_OUT --image $TAG --no-gate
exit $rc
