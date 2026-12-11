import json, sys
for f in sys.argv[1:]:
    tot_out = tot_dec = tot_think = 0
    print("==", f)
    for line in open(f):
        r = json.loads(line)
        if 'task' not in r:
            continue
        tot_out += r['output_tokens']; tot_dec += r['decode_s']; tot_think += r['reasoning_tokens']
        s = r.get('segments', {})
        print(f"  {r['task']:26s} out={r['output_tokens']:6d} think={r['reasoning_tokens']:6d} dec_s={r['decode_s']:7.2f} tok/s={r['decode_tok_s']:6.1f} req={r['requests']} len={r['length_stops']} think_tok_s={s.get('thinking_tok_s')} vis_tok_s={s.get('visible_tok_s')}")
    print(f"  TOTAL out={tot_out} think={tot_think} dec={tot_dec:.1f} tok/s={tot_out/tot_dec:.1f}")
