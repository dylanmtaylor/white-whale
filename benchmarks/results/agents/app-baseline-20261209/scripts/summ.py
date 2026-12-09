import json,sys,statistics as st
def load(f):
    rs=[json.loads(l) for l in open(f)]
    return [r for r in rs if not r.get('summary') and not r.get('log')], next((r for r in rs if r.get('summary')),None)
for f in sys.argv[1:]:
    ts,s=load(f)
    print(f"== {f}  regime={s.get('regime')} wall={s['wall_s']} out={s['output_tokens']} decode_tok_s={s['decode_tok_s']} wall_tok_s={s['wall_tok_s']} think={s['thinking_share']} tps={s.get('tokens_per_step')} acc/st={s.get('accepted_per_step')} prop/st={s.get('proposed_per_step')} sha={s['sha256'][:12]} errors={s.get('errors')} log_error={s.get('log_error')}")
    if s.get('clients_summary'): print("  clients", json.dumps(s['clients_summary']), "aggregate", s.get('aggregate_tok_s'))
    sg=s['segments']; print("  seg", {k:sg[k] for k in ['prefill_share','decode_share','tool_share','thinking_tok_s','visible_tok_s','thinking_tokens_per_step','thinking_drafted_accepted_per_step','visible_drafted_accepted_per_step','restored_tokens','computed_prompt_tokens'] if k in sg})
    if s.get('probe_rates'): print("  probe", json.dumps(s['probe_rates']))
    for t in ts:
        rows=t['rows']; tt=[r['ttft_s'] for r in rows]
        pr=t.get('probe_rates') or {}
        print(f"  {t['client'] if 'client' in t else ''} {t['task']:22s} wall={t['wall_s']:.1f} out={t['output_tokens']} tok/s={t['decode_tok_s']} think={t['thinking_share']} tps={t.get('tokens_per_step')} sha={t['sha256'][:12]} ttft mean={st.mean(tt):.3f} max={max(tt):.3f} pre={t['segments'].get('prefill_share')} dec={t['segments'].get('decode_share')} len_stops={t.get('length_stops')} p={pr.get('p')} q={pr.get('q')} top4={pr.get('top4')} gshare={pr.get('gated_step_share')} gtime={pr.get('gated_time_share')} gms={pr.get('gated_step_ms')}")
