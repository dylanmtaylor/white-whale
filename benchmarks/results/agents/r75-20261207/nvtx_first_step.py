"""nvtx_first_step.py <sqlite>...: NVTX 'attention' ranges per device-0 step for the first 3 full steps and the median
(split argmax doc 10.2: read host rows only when the first step has all 40 layers' ranges)."""
import sqlite3, sys, statistics, bisect
for f in sys.argv[1:]:
    c = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
    g = [r[0] for r in c.execute("select k.start from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where s.value='gather_embed' and k.deviceId=0 order by k.start")]
    # NVTX start of the API call that launched each gather_embed: use the runtime API row of the same correlation id
    ga = [r[0] for r in c.execute("select r.start from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName join CUPTI_ACTIVITY_KIND_RUNTIME r on r.correlationId=k.correlationId where s.value='gather_embed' and k.deviceId=0 order by r.start")]
    a = sorted(r[0] for r in c.execute("select n.start from NVTX_EVENTS n where n.text='attention'"))
    per = [bisect.bisect_left(a, ga[i+1]) - bisect.bisect_left(a, ga[i]) for i in range(len(ga)-1)]
    print(f.split('/')[-1], "first steps", per[:3], "median", statistics.median(per) if per else None, "steps", len(per))
