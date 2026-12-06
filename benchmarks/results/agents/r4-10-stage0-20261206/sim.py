# Per-layer steady-state model of the resident decode path, single host thread.
# Units: microseconds, traced (nsys) costs. Resources: host H, owner stream O, peer stream P.
import sys
HOP=15.0      # cross-device event / copy handoff latency
RB=20.0       # route D2H + host wake
LL=5.0        # launch-to-start latency
def sim(groups, tp, layers=40, P=None, verbose=False):
    """groups: list of dicts with per-group costs. tp: TP-dense joins on (peer computes halves on its legacy stream)."""
    H=0.0; O=0.0; Pq=0.0
    done_finish={g:0.0 for g in range(len(groups))}   # GPU time the group's residual is ready on owner (next layer attn dep)
    hostbusy=0.0
    for L in range(layers):
        router_done={}; issue_ffn={}
        # 1) issue attention + FFN entry for each group
        for gi,g in enumerate(groups):
            seg=g['g_attn']/ (3 if tp else 1)
            # host issue of the attention block
            H+=g['h_attn']; hostbusy+=g['h_attn']
            t=max(O,H+LL,done_finish[gi])
            if tp:
                for j in range(2):
                    t+=seg                     # owner segment before the join
                    # peer half: input crosses, peer computes behind its queue, result returns
                    ps=max(Pq,t+HOP); pe=ps+g['g_tp']; Pq=pe
                    t=max(t,pe+HOP)            # owner waits for the half
                t+=seg
            else:
                t+=g['g_attn']+g['g_tpfull']
            H+=g['h_ffn']; hostbusy+=g['h_ffn']
            t=max(t,H+LL)+g['g_router']
            O=t; router_done[gi]=t
        # 2) per group: wait routes, acquire, launch experts on both GPUs
        exp_done={}
        for gi,g in enumerate(groups):
            H=max(H,router_done[gi]+RB)          # res_wait (blocking)
            H+=g['h_acq']; hostbusy+=g['h_acq']
            H+=g['h_launch']; hostbusy+=g['h_launch']
            # owner experts (h_post, the peer-collect allocator, runs after the launches)
            os_=max(O,H+LL); oe=os_+g['g_exp']; O=oe
            # peer: staging copy (x+routes) then experts after fetches
            ps=max(Pq,H+LL,router_done[gi]+HOP)+g['fetch']
            pe=ps+g['g_exp']; Pq=pe
            exp_done[gi]=(oe,pe)
            H+=g.get('h_post',0); hostbusy+=g.get('h_post',0)
        # 3) finish per group (collect from peer + residual on owner)
        for gi,g in enumerate(groups):
            H+=g['h_fin']; hostbusy+=g['h_fin']
            oe,pe=exp_done[gi]
            t=max(O,H+LL,pe+HOP)+g['g_fin']
            O=t; done_finish[gi]=t
    end=max(O,Pq,max(done_finish.values()))
    return end/layers, hostbusy/layers
def single(R=37):
    return dict(h_attn=308,h_ffn=75,h_acq=157,h_launch=50,h_post=209,h_fin=7,
                g_attn=484,g_tp=40,g_tpfull=0,g_router=16,g_exp=480+34+10,fetch=186,g_fin=40)
def group(n_groups, R_total=37, infl=0.315, tp=True, collect_persistent=True, alloc_today=False):
    S=5.2; Sg=S/n_groups; Rg=R_total/n_groups
    h_attn=143+31.7*Sg
    h_ffn=68+(75-68)*Sg/S
    h_acq=14+ (81-14)*(Sg-1)/(S-1)+76/n_groups
    h_launch=44+6*(Sg-1)/(S-1) + (0 if collect_persistent else (209 if not alloc_today else 209/n_groups))
    g_attn=(3330+433*Rg)/40
    D_share=(1+infl)/n_groups
    g_exp=480*D_share + 12+22*(Rg-8)/29 + 10
    g_tp=19.5+(37.5-19.5)*(Rg-8)/29 + 2.6
    g_tpfull=0 if tp else 38+ (41-38)*(Rg-8)/29
    return dict(h_attn=h_attn,h_ffn=h_ffn,h_acq=h_acq,h_launch=h_launch,h_fin=7,
                g_attn=g_attn,g_tp=g_tp,g_tpfull=g_tpfull,g_router=16,g_exp=g_exp,fetch=186/n_groups,g_fin=35+5*Rg/37)
if __name__=='__main__':
    cyc,hb=sim([single()],tp=True)
    print(f'today single batch, TP on: modelled {cyc:.0f} us/layer (measured traced 1752 = 70.1 ms / 40); host busy {hb:.0f} us/layer')
    for infl in (0.0,0.15,0.315,0.35):
      for tp in (True,False):
        for pers in (True,False):
            gs=[group(2,infl=infl,tp=tp,collect_persistent=pers)]*2
            cyc,hb=sim(gs,tp=tp)
            print(f'two groups infl={infl:.3f} TP={"on " if tp else "off"} collect={"persistent" if pers else "today alloc"}: {cyc:.0f} us/layer ({cyc*40/1000:.1f} ms/pass), host busy {hb:.0f} us/layer ({hb*40/1000:.1f} ms)')
    g=group(2); print({k:round(v,1) for k,v in g.items()})
    # host-only bound: zero GPU time
    gs=[dict(group(2),g_attn=0,g_tp=0,g_tpfull=0,g_router=0,g_exp=0,fetch=0,g_fin=0)]*2
    print('host-only bound (GPU free):', round(sim(gs,tp=False)[0]),'us/layer')
    gs=[dict(group(2),h_attn=0,h_ffn=0,h_acq=0,h_launch=0,h_fin=0)]*2
    print('GPU-only bound (host free), TP on:', round(sim(gs,tp=True)[0]),' TP off:', round(sim([dict(group(2,tp=False),h_attn=0,h_ffn=0,h_acq=0,h_launch=0,h_fin=0)]*2,tp=False)[0]))
    gs=[dict(single(),h_attn=0,h_ffn=0,h_acq=0,h_launch=0,h_fin=0)]
    print('today GPU-only bound:', round(sim(gs,tp=True)[0]))
