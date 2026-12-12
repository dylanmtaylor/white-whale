#!/bin/bash
# Session T step 1: CPU tests on review/pdl-lean-rebased a9ff8c8f (scratch worktree): cargo test with the production
# features, then with pdl-check, then the Python suite. One build at a time, nice 10.
S=/home/theo/llm/white-whale/benchmarks/results/agents/session-t-20261213
cd /tmp/ww-pdl-lean || exit 2
export WW_FLASHINFER_DIR=$HOME/.cache/flashinfer-946200de-handoff
echo "$(date -Is) cargo test prod" 
nice -n 10 cargo test --release --locked --features recipe-prefill,flashinfer-prefill > $S/cargotest-prod.log 2>&1; echo "$(date -Is) prod rc=$?"
nice -n 10 cargo test --release --locked --features recipe-prefill,flashinfer-prefill,pdl-check > $S/cargotest-pdlcheck.log 2>&1; echo "$(date -Is) pdlcheck rc=$?"
python3 -m unittest discover -s tests -p 'test_*.py' > $S/pytest.log 2>&1; echo "$(date -Is) python rc=$?"
echo ALLDONE
