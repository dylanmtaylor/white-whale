#!/bin/bash
# usage: build_tests.sh CHECKOUT NAME: the production-feature test binary of CHECKOUT through tools/ww_build.sh
# (cargo test --release --locked --features recipe-prefill,flashinfer-prefill --no-run), recipe kernels and the
# tokenizer of the 1214 pack; the unit-test binary is copied to $S/bin/white_whale-NAME (the shared target directory's
# next `cargo clean -p` would remove it).
S=$(cd "$(dirname "$0")" && pwd); C=$1; N=$2
cd "$C" || exit 2
export WW_RECIPE_DIR=/mnt/models/dsv41-flash-1214-exl3/recipe WW_PACK=/mnt/models/dsv41-flash-1214-exl3
export WW_FLASHINFER_DIR=${WW_FLASHINFER_DIR:-$HOME/.cache/flashinfer-946200de-handoff}
echo "$(date -Is) build $N at $(git -C "$C" rev-parse --short=8 HEAD)"
env -u SHELLOPTS bash tools/ww_build.sh cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    --no-run --message-format=json-render-diagnostics > "$S/build-$N.json" 2> "$S/build-$N.err"; rc=$?
echo "$(date -Is) rc=$rc"
[ $rc = 0 ] || { tail -20 "$S/build-$N.err"; exit $rc; }
exe=$(python3 -I -c '
import json, sys
for l in open(sys.argv[1]):
    try: m = json.loads(l)
    except Exception: continue
    t = m.get("target") or {}
    if m.get("reason") == "compiler-artifact" and m.get("executable") and t.get("name") == "white-whale" and "bin" in t.get("kind", []) and (m.get("profile") or {}).get("test"):
        print(m["executable"])' "$S/build-$N.json" | tail -1)
[ -n "$exe" ] || { echo "no unit-test binary in the build output"; exit 3; }
cp "$exe" "$S/bin/white_whale-$N" && echo "copied $exe -> $S/bin/white_whale-$N ($(sha256sum "$S/bin/white_whale-$N" | cut -c1-12))"
