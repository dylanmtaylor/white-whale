#!/bin/bash
# clients.sh cc|omp|codex|omp-deepseek : one live client session of G-b1 (two user turns, tool use) through LiteLLM :4000,
# with the model-cli environment. Output in gb1/<client>.*; scratch dirs under /tmp/sn-gb1. Keys stay in the env only.
set -u
D=$(cd "$(dirname "$0")" && pwd); C=$1; W=/tmp/sn-gb1/$C; mkdir -p "$W"
cp -n /tmp/sn-gb1/cc/spec.md "$W/" 2>/dev/null; [ -f "$W/inventory.py" ] || cp /tmp/sn-gb1/cc/inventory.py "$W/"
P1='Read spec.md and inventory.py. Then implement the complete Inventory class in inventory.py exactly as the spec says (all methods, with docstrings), by writing the whole file. Then run `python3 -c "import inventory"` to check it imports. Reply with one short sentence at the end.'
P2='Now write test_inventory.py with unittest tests that cover every method of the spec (errors included), run it with `python3 -m unittest -q test_inventory`, and fix inventory.py if a test fails. Reply with one short sentence at the end.'
P3='Thanks. In one or two sentences: which method was the hardest to get right, and why?'
if [ "${LONG:-0}" = 1 ]; then  # user turns after long text answers (session N addendum)
    P1='Read inventory.py. Then, without changing any file, explain in detail (about 700 words) how you would extend it to support several warehouses, including the data model and the method changes.'
    P2='Now summarise that plan in three short bullet points.'
    P3='Which of those three points is the riskiest, and why? Answer in about 300 words.'
fi
cd "$W" || exit 1
case $C in
cc)
    eval "$(model-cli claude white-whale 2>/dev/null | sed '$d' | sed 's/ \\$//; s/^/export /')"
    export ANTHROPIC_MODEL="$ANTHROPIC_DEFAULT_OPUS_MODEL"
    U=$(python3 -c 'import uuid; print(uuid.uuid4())')
    for i in 1 2 3; do
        p=P$i; flag=$([ $i = 1 ] && echo --session-id || echo --resume)
        timeout 540 claude -p --dangerously-skip-permissions $flag "$U" --max-turns 10 --output-format stream-json --verbose "${!p}" \
            > "$D/cc${LONG:+L}.turn$i.jsonl" 2> "$D/cc${LONG:+L}.turn$i.err"; echo "cc turn $i rc=$?"
    done ;;
omp|omp-deepseek)
    alias=anthropic; [ $C = omp-deepseek ] && alias=deepseek
    cmd=$(model-cli omp white-whale --alias $alias 2>/dev/null)
    pre=$(printf '%s\n' "$cmd" | sed '$d' | sed 's/ \\$//')
    run=$(printf '%s\n' "$cmd" | tail -1)
    U=$(python3 -c 'import uuid; print(uuid.uuid4())')
    for i in 1 2 3; do
        p=P$i
        eval "env $pre timeout 540 $run -p --session-dir $W/sessions --session-id $U \"\${!p}\"" \
            > "$D/$C${LONG:+L}.turn$i.txt" 2> "$D/$C${LONG:+L}.turn$i.err" < /dev/null; echo "$C turn $i rc=$?"
    done ;;
codex)
    cmd=$(model-cli codex white-whale 2>/dev/null)
    pre=$(printf '%s\n' "$cmd" | head -1 | sed 's/ \\$//')
    args=$(printf '%s\n' "$cmd" | sed '1,2d' | sed 's/ \\$//' | tr '\n' ' ')
    eval "env $pre timeout 540 codex exec --skip-git-repo-check --dangerously-bypass-approvals-and-sandbox $args \"\$P1\"" \
        > "$D/codex.turn1.txt" 2> "$D/codex.turn1.err" < /dev/null; echo "codex turn 1 rc=$?"
    for i in 2 3; do p=P$i
        eval "env $pre timeout 540 codex exec --skip-git-repo-check --dangerously-bypass-approvals-and-sandbox $args resume --last \"\${!p}\"" \
            > "$D/codex.turn$i.txt" 2> "$D/codex.turn$i.err" < /dev/null; echo "codex turn $i rc=$?"
    done ;;
esac
