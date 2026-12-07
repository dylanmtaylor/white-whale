import re
import csv,sys,collections,statistics as st
rows=list(csv.reader(open('raw.csv')))
h=rows[0]; units=rows[1]; data=rows[2:]
ix={k:i for i,k in enumerate(h)}
want=['gpu__time_duration.sum','dram__bytes_op_read.sum','dram__bytes_op_write.sum','lts__t_bytes.sum','sm__warps_active.avg.pct_of_peak_sustained_active','sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active','smsp__issue_active.avg.pct_of_peak_sustained_active','sm__cycles_active.avg','sm__cycles_elapsed.avg','sm__ctas_launched.sum','l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum','l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum','dram__throughput.avg.pct_of_peak_sustained_elapsed','launch__registers_per_thread']
print({w:units[ix[w]] for w in want})
split=int(sys.argv[1]) if len(sys.argv)>1 else 934
g=collections.defaultdict(list)
for r in data:
    i=int(r[ix['ID']]); ph='c1' if i<split else 'c6'
    kn=r[ix['Kernel Name']]; kn=re.sub(r'^void ','',kn); kn=kn.replace('<unnamed>::',''); name=re.match(r'[A-Za-z_0-9:]+(<[^()]*>)?',kn).group(0).split('::')[-1]
    g[(ph,name,r[ix['Grid Size']],r[ix['Block Size']])].append(r)
def f(x):
    try: return float(x.replace(',',''))
    except: return float('nan')
print("phase kernel grid block n | us | dramR MB | dramW MB | L2 MB | dram% | GB/s rd | warps% | issue% | lsu% | smfill | ctas | local ld/st B | regs")
for k in sorted(g, key=lambda k:(k[0],k[1],-len(g[k]))):
    rs=g[k]; m=lambda w: st.median([f(r[ix[w]]) for r in rs])
    t=m('gpu__time_duration.sum')  # units below
    print(f"{k[0]} {k[1]} {k[2]} {k[3]} n={len(rs)} | {t:.1f} | {m('dram__bytes_op_read.sum'):.3f} | {m('dram__bytes_op_write.sum'):.3f} | {m('lts__t_bytes.sum'):.2f} | {m('dram__throughput.avg.pct_of_peak_sustained_elapsed'):.1f} | {m('dram__bytes_op_read.sum')/t*1e3 if t else 0:.0f} | {m('sm__warps_active.avg.pct_of_peak_sustained_active'):.1f} | {m('smsp__issue_active.avg.pct_of_peak_sustained_active'):.1f} | {m('sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active'):.1f} | {m('sm__cycles_active.avg')/max(m('sm__cycles_elapsed.avg'),1):.2f} | {m('sm__ctas_launched.sum'):.0f} | {m('l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum'):.0f}/{m('l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum'):.0f} | {m('launch__registers_per_thread'):.0f}")
