import sys; sys.path.insert(0,'/home/theo/llm/white-whale/benchmarks/harness'); sys.path.insert(0,'/home/theo/llm/white-whale/tools')
import turn_ttft as tt
from pathlib import Path
for p in sys.argv[1:]:
    print('==', p)
    for r in tt.classify_run(Path(p)):
        if len(sys.argv) > 2 or True:
            print(f"c{r['client']} {r['task'][:18]:18} t{r['turn']} r{r['request']} {r['structural']:5} prompt {r['prompt']:6} rest {r['restored']:6} tail {r['tail']:6} {r['kind']:16} ttft {r['ttft_s'] and round(r['ttft_s'],3)} out {r['output_tokens']} {r['finish']} wait {r['own_wait_ms'] and round(r['own_wait_ms'])}")
