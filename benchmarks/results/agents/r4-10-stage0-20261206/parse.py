import gzip,re,sys,datetime,collections
def ts(s):
    s=s[:26]+'Z' if len(s)>27 else s
    return datetime.datetime.strptime(s[:26],'%Y-%m-%dT%H:%M:%S.%f')
def load(path):
    out=[]
    for line in gzip.open(path,'rt',errors='replace'):
        m=re.match(r'(\S+) moe pass=(\w+) rows=(\d+) routes=(\d+) unique_layer_experts=(\d+) expert_uploads=(\d+)',line)
        if m:
            out.append((ts(m.group(1)),m.group(2),int(m.group(3)),int(m.group(4)),int(m.group(5)),int(m.group(6))))
    return out
def phases(meta):
    # returns list of (name, end_local)
    res=[]
    for line in open(meta):
        m=re.match(r'(\w[\w-]*)_rc=0 (\S+)',line) or re.match(r'prime_wall_s=\S+ prime_rc=0 (\S+)',line)
        if line.startswith('prime_wall'):
            t=line.split()[-1]; res.append(('prime',t))
        elif m and not line.startswith('prime'):
            res.append((m.group(1),m.group(2)))
    return res
if __name__=='__main__':
    base=sys.argv[1]
    ph=phases(base+'.meta')
    print(ph)
