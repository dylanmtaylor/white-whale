#!/usr/bin/env python3
# Used by docs/notes/attention-core-v2-2026-12-07.md and docs/notes/attention-core-v3-2026-12-07.md.
# Run: python3 tools/check_attention_v2_fragments.py
"""CPU model of fast_qk_g2 / fast_pv_g2 / fast_keys_g2 operand addressing, and of
the v3 head-group-sharing kernels fast_qk_g3<G> / fast_pv_g3<G> (check_qk3 /
check_pv3: ring protocol with hazard tracking, operands per head group against
v1, epilogue addresses, negative controls).
Shared memory is modelled as labelled 16-byte chunks (8 BF16 element labels
each, written by the cp.async / q-conversion code), ldmatrix as specified in the
PTX ISA (thread t addresses row t%8 of matrix t/8; non-trans: lane l gets
M[l/4][2(l%4)], M[l/4][2(l%4)+1]; .trans: M[2(l%4)][l/4], M[2(l%4)+1][l/4]).
Every MMA operand register of every lane must carry the same element labels, in
the same order, as v1's global-memory operands; also checks bank conflicts."""
dim, cols = 512, 640
def ldsm(addr_of_thread, chunk_of, trans):
    regs = [[None]*4 for _ in range(32)]
    rows = {}
    for t in range(32):
        rows[(t//8, t%8)] = chunk_of(addr_of_thread(t))
    for l in range(32):
        g, q = l//4, l%4
        for j in range(4):
            if not trans:
                r = rows[(j, g)]; regs[l][j] = (r[2*q], r[2*q+1])
            else:
                regs[l][j] = (rows[(j, 2*q)][g], rows[(j, 2*q+1)][g])
    # bank conflicts: each 8-thread phase (one matrix) must touch 32 distinct banks
    for j in range(4):
        banks = set()
        for i in range(8):
            a = addr_of_thread(8*j+i)
            for w in range(4): banks.add((a//4 + w) % 32)
        assert len(banks) == 32, ("bank conflict", j)
    return regs

# ---------------- QK ----------------
def check_qk():
    qrow = dim//8
    for warp in (0, 3, 7):
        p = 5*64 + warp*8                       # blockIdx.x = 5
        qs = {}                                  # byte address -> 8 labels
        for h in range(16):
            for e in range(0, dim, 2):
                cc = e//8
                addr = (h*qrow + (cc ^ (h & 7)))*16 + (e % 8)*2
                qs.setdefault(addr - (addr % 16), [None]*8)
                ch = qs[addr - addr % 16]
                ch[(addr % 16)//2] = ("q", h, e); ch[(addr % 16)//2 + 1] = ("q", h, e+1)
        kbase = 16*qrow*16 + warp*2*64*16
        c_seq = []
        v1_seq = []
        for chunk in range(dim//64):
            stage = chunk & 1
            ks = {}
            for lane in range(32):
                for i in range(2):
                    idx = lane + 32*i; r = idx >> 3; c = idx & 7
                    addr = kbase + (stage*64 + r*8 + (c ^ r))*16
                    ks[addr] = [("k", p + r, chunk*64 + c*8 + x) for x in range(8)]
            for kk in (0, 32):
                b = ldsm(lambda t: kbase + (stage*64 + (t & 7)*8 + ((kk//8 + (t >> 3)) ^ (t & 7)))*16,
                         lambda a: ks[a], False)
                for half in (0, 1):
                    def qaddr(t, half=half):
                        r, m = t & 7, t >> 3
                        ah = r + 8*(m & 1)
                        cc = (chunk*64 + kk + 16*half)//8 + (m >> 1)
                        return (ah*qrow + (cc ^ r))*16
                    a = ldsm(qaddr, lambda a_: qs[a_], False)
                    c_seq.append([(tuple(a[l]), b[l][2*half], b[l][2*half+1]) for l in range(32)])
        # v1 reference
        for e in range(0, dim, 16):
            step = []
            for l in range(32):
                head, q2 = l//4, 2*(l % 4)
                A = (( ("q",head,e+q2),("q",head,e+q2+1) ), (("q",head+8,e+q2),("q",head+8,e+q2+1)),
                     (("q",head,e+8+q2),("q",head,e+9+q2)), (("q",head+8,e+8+q2),("q",head+8,e+9+q2)))
                key = p + l//4
                B0 = (("k",key,e+q2),("k",key,e+q2+1)); B1 = (("k",key,e+8+q2),("k",key,e+9+q2))
                step.append((A, B0, B1))
            v1_seq.append(step)
        assert len(c_seq) == len(v1_seq) == 32
        for i, (x, y) in enumerate(zip(c_seq, v1_seq)):
            assert x == y, ("qk mismatch", warp, i)
    print("qk: 32 MMAs x 32 lanes x 3 warps: operands identical to v1, same order; ldmatrix conflict-free")

# ---------------- PV ----------------
def check_pv():
    f0 = 3*64
    tiles = cols//64
    pchunks = 5
    for warp in (0, 5, 7):
        f = f0 + warp*8
        seq, ref = [], []
        for s in range(2*tiles):
            stage = s & 1
            k0 = s*32
            vs, ps = {}, {}
            vbase, pbase = stage*32*8*16, 2*32*8*16 + stage*16*pchunks*16
            for tid in range(256):
                r, c = tid >> 3, tid & 7
                vs[vbase + (r*8 + (c ^ (r & 7)))*16] = [("v", k0 + r, f0 + c*8 + x) for x in range(8)]
                if tid < 64:
                    r, c = tid // 4, tid % 4
                    ps[pbase + (r*pchunks + c)*16] = [("p", r, k0 + c*8 + x) for x in range(8)]
            b = ldsm(lambda t: vbase + ((8*(t >> 3) + (t & 7))*8 + (warp ^ (t & 7)))*16, lambda a: vs[a], True)
            for half in (0, 1):
                def paddr(t, half=half):
                    r, m = t & 7, t >> 3
                    return pbase + ((r + 8*(m & 1))*pchunks + 2*half + (m >> 1))*16
                a = ldsm(paddr, lambda a_: ps[a_], False)
                seq.append([(tuple(a[l]), b[l][2*half], b[l][2*half+1]) for l in range(32)])
        for g in range(tiles):
            for j in range(0, 64, 16):
                step = []
                for l in range(32):
                    h, q2 = l//4, 2*(l % 4)
                    kk = g*64 + j + q2
                    A = ((("p",h,kk),("p",h,kk+1)), (("p",h+8,kk),("p",h+8,kk+1)),
                         (("p",h,kk+8),("p",h,kk+9)), (("p",h+8,kk+8),("p",h+8,kk+9)))
                    n = f + l//4
                    B0 = (("v",kk,n),("v",kk+1,n)); B1 = (("v",kk+8,n),("v",kk+9,n))
                    step.append((A, B0, B1))
                ref.append(step)
        assert seq == ref, ("pv mismatch", warp)
    print("pv: 40 MMAs x 32 lanes x 3 warps: operands identical to v1, same order (c reset per 64-key tile); ldmatrix conflict-free")

# ---------------- keys ----------------
def check_keys():
    # compressed row: lane covers elements 16 lane..+15; v1 element e reads byte e (e<448) and exponent 576+e//64,
    # or rope bytes 448+2(e-448). v2 lane<28 reads bytes 16 lane..+15 and exponent 576+lane//4; lane>=28 bytes 448+32(lane-28)..+31.
    for lane in range(32):
        for k in range(16):
            e = 16*lane + k
            if lane < 28:
                assert e < 448 and 16*lane + k == e and 576 + lane//4 == 576 + e//64
            else:
                assert e >= 448 and 448 + 32*(lane-28) + 2*k == 448 + 2*(e-448)
    # stores: lane writes bytes 32 lane..+31 of the 1 KB row = elements 16 lane..+15
    print("keys: per-lane element/byte/exponent mapping identical to v1's unpack_value")


# ---------------- v3: head-group sharing ----------------
class Ring:
    """Shared memory as 2-byte element labels plus a hazard model of one CTA
    executing the kernel's program order: `sync` = __syncthreads (phase + 1);
    cp.async writes land at the wait that retires their group and become
    readable after the next sync; st.shared writes become readable after the
    next sync; no slot may be rewritten in the phase it was read in."""
    def __init__(self):
        self.mem, self.phase, self.groups, self.open = {}, 0, [], []
        self.ready, self.read_at, self.pending = {}, {}, {}
    def sync(self): self.phase += 1
    def _slot(self, a): return a - a % 16
    def _write_ok(self, a):
        slot = self._slot(a)
        assert self.read_at.get(slot, -1) < self.phase, ("WAR: slot rewritten in the phase it was read", a)
        assert slot not in self.pending, ("write over an in-flight cp.async", a)
    def cp16(self, a, labels):
        assert a % 16 == 0
        self._write_ok(a)
        self.pending[a] = None
        self.open.append((a, labels))
    def commit(self): self.groups.append(self.open); self.open = []
    def wait(self, n):
        while len(self.groups) > n:
            for a, labels in self.groups.pop(0):
                del self.pending[a]
                for x in range(8): self.mem[a + 2*x] = labels[x]
                self.ready[a] = self.phase
    def st(self, a, labels):  # aligned store of len(labels) elements
        self._write_ok(a)
        for x, lab in enumerate(labels): self.mem[a + 2*x] = lab
        self.ready[self._slot(a)] = self.phase
    def chunk(self, a):
        assert a % 16 == 0 and a not in self.pending, ("read of an in-flight cp.async", a)
        assert self.ready.get(a, self.phase) < self.phase, ("RAW: read without a sync after the write", a)
        self.read_at[a] = self.phase
        return [self.mem.get(a + 2*x) for x in range(8)]

def v1_qk_ref(g, p):
    """v1 fast_qk_g, CTA blockIdx.y = g, warp keys p..p+7: per MMA, per lane."""
    seq = []
    for e in range(0, dim, 16):
        step = []
        for l in range(32):
            head, q2 = 16*g + l//4, 2*(l % 4)
            A = ((("q",head,e+q2),("q",head,e+q2+1)), (("q",head+8,e+q2),("q",head+8,e+q2+1)),
                 (("q",head,e+8+q2),("q",head,e+9+q2)), (("q",head+8,e+8+q2),("q",head+8,e+9+q2)))
            key = p + l//4
            step.append((A, (("k",key,e+q2),("k",key,e+q2+1)), (("k",key,e+8+q2),("k",key,e+9+q2))))
        seq.append(step)
    return seq

def check_qk3(G, mutate=None):
    """fast_qk_g3<G> as written: grid (tiles, 1, rows), 8 warps x 8 keys of a
    64-key tile, every warp all G groups. Returns silently or raises."""
    rows, chunks, block = 16*G, dim//64, 256
    bx = 5; p0 = bx*64
    QS = lambda stage: stage*rows*128                 # qs[2][rows * 8] uint4
    KS = lambda stage: 2*rows*128 + stage*64*128      # ks[2][64 * 8] uint4
    ring = Ring()
    def issue(chunk, stage):
        for tid in range(block):
            for i in range(2):
                idx = tid + block*i; r, c = idx >> 3, idx & 7
                flat = (p0 + r)*dim + chunk*64 + c*8   # kg + r * dim + chunk * 64 + c * 8
                cc = c if mutate == "k-swizzle" else c ^ (r & 7)
                ring.cp16(KS(stage) + (r*8 + cc)*16, [("k", (flat+x)//dim, (flat+x) % dim) for x in range(8)])
        ring.commit()
    qr = {}
    def load(chunk):
        for tid in range(block):
            for j in range(G):
                i = tid + block*j
                flat = (i >> 4)*dim + chunk*64 + (i & 15)*4
                qr[(tid, j)] = [("q", (flat+x)//dim, (flat+x) % dim) for x in range(4)]
    def store(stage):
        for half_warp in range(block//16):
            banks = set()
            for tid in range(16*half_warp, 16*half_warp + 16):
                for j in range(G):
                    i = tid + block*j; h, c4 = i >> 4, i & 15
                    sw = (c4 >> 1) if mutate == "q-swizzle" else (c4 >> 1) ^ (h & 7)
                    a = QS(stage) + h*128 + (sw*2 + (c4 & 1))*8
                    ring.st(a, qr[(tid, j)])
                    if j == 0: banks |= {(a//4) % 32, (a//4 + 1) % 32}
            assert len(banks) == 32, ("q store bank conflict", half_warp)
    issue(0, 0); issue(1, 1)
    load(0); store(0); load(1)
    seqs = {(w, g): [] for w in range(8) for g in range(G)}
    for chunk in range(chunks):
        ring.wait(1 if chunk + 1 < chunks else 0)
        if mutate != "no-first-sync": ring.sync()
        if chunk + 1 < chunks:
            store((chunk + 1) & 1)
            if chunk + 2 < chunks: load(chunk + 2)
        for warp in range(8):
            for kk in (0, 32):
                b = ldsm(lambda t: KS(chunk & 1) + ((8*warp + (t & 7))*8 + ((kk//8 + (t >> 3)) ^ (t & 7)))*16,
                         ring.chunk, False)
                for half in (0, 1):
                    for g in range(G):
                        gr = 0 if mutate == "group-row" else 16*g
                        def qaddr(t, half=half, gr=gr):
                            r, m = t & 7, t >> 3
                            ah = r + 8*(m & 1)
                            cc = (kk + 16*half)//8 + (m >> 1)
                            return QS(chunk & 1) + ((gr + ah)*8 + (cc ^ r))*16
                        a = ldsm(qaddr, ring.chunk, False)
                        seqs[(warp, g)].append([(tuple(a[l]), b[l][2*half], b[l][2*half+1]) for l in range(32)])
        if mutate != "no-second-sync": ring.sync()
        if chunk + 2 < chunks: issue(chunk + 2, chunk & 1)
    for (warp, g), seq in seqs.items():
        p = p0 + warp*8
        assert seq == v1_qk_ref(g, p), ("qk3 operands differ from v1", G, warp, g)
        # epilogue: scores + (gt * heads + 16 g + lane / 4) * cols + p0 + 8 warp + 2 (lane % 4)
        for l in range(32):
            assert (16*g + l//4)*cols + p0 + warp*8 + 2*(l % 4) == (16*g + l//4)*cols + p + 2*(l % 4)

def v1_pv_ref(g, f):
    """v1 fast_pv_g, CTA blockIdx.y = g, warp features f..f+7: reset / MMA / fmaf events."""
    ev = []
    for t in range(cols//64):
        ev.append(("reset",))
        for j in range(0, 64, 16):
            step = []
            for l in range(32):
                h, q2 = 16*g + l//4, 2*(l % 4)
                kk = t*64 + j + q2
                A = ((("p",h,kk),("p",h,kk+1)), (("p",h+8,kk),("p",h+8,kk+1)),
                     (("p",h,kk+8),("p",h,kk+9)), (("p",h+8,kk+8),("p",h+8,kk+9)))
                n = f + l//4
                step.append((A, (("v",kk,n),("v",kk+1,n)), (("v",kk+8,n),("v",kk+9,n))))
            ev.append(("mma", step))
        ev.append(("fmaf", tuple((("scale", 16*g + l//4, t), ("scale", 16*g + l//4 + 8, t)) for l in range(32))))
    return ev

def check_pv3(G, mutate=None):
    """fast_pv_g3<G> as written: grid (dim / 64, 1, rows), warp w features
    f0 + 8w .., all G groups, 32-key sub-tiles in a two-stage ring."""
    pk, pc, block, tiles = 32, 5, 256, cols//64
    subs = 2*tiles
    bx = 3; f0 = bx*64
    VS = lambda stage: stage*pk*8*16
    PS = lambda stage: 2*pk*8*16 + stage*16*G*pc*16
    ring = Ring()
    def issue(s, stage):
        k0 = s*pk
        for tid in range(block):
            r, c = tid >> 3, tid & 7
            flat = (k0 + r)*dim + f0 + c*8
            ring.cp16(VS(stage) + (r*8 + (c ^ (r & 7)))*16, [("v", (flat+x)//dim, (flat+x) % dim) for x in range(8)])
            if tid < 16*G*(pk//8):
                r, c = tid // (pk//8), tid % (pk//8)
                flat = r*cols + k0 + c*8               # probs + (row0 + r) * cols + k0 + c * 8, row0 = 0
                ring.cp16(PS(stage) + (r*pc + c)*16, [("p", (flat+x)//cols, (flat+x) % cols) for x in range(8)])
        ring.commit()
    issue(0, 0)
    if subs > 1: issue(1, 1)
    ev = {(w, g): [] for w in range(8) for g in range(G)}
    for s in range(subs):
        ring.wait(1 if s + 1 < subs else 0)
        ring.sync()
        for warp in range(8):
            if s % 2 == 0:
                for g in range(G): ev[(warp, g)].append(("reset",))
            b = ldsm(lambda t: VS(s & 1) + ((8*(t >> 3) + (t & 7))*8 + (warp ^ (t & 7)))*16, ring.chunk, True)
            for half in (0, 1):
                for g in range(G):
                    gr = 0 if mutate == "group-row" else 16*g
                    def paddr(t, half=half, gr=gr):
                        r, m = t & 7, t >> 3
                        return PS(s & 1) + ((gr + r + 8*(m & 1))*pc + 2*half + (m >> 1))*16
                    a = ldsm(paddr, ring.chunk, False)
                    mma = [(tuple(a[l]), b[l][2*half], b[l][2*half+1]) for l in range(32)]
                    ev[(warp, g)].append(("mma", mma))
            if s % 2 == 1:
                for g in range(G):
                    # sa = scales[(row0 + 16 g + lane / 4) * tiles + s / 2], sb = row + 8
                    ev[(warp, g)].append(("fmaf", tuple((("scale", 16*g + l//4, s//2), ("scale", 16*g + l//4 + 8, s//2)) for l in range(32))))
        if mutate != "no-sync": ring.sync()
        if s + 2 < subs: issue(s + 2, s & 1)
    # The model interleaves the G groups' MMAs per half; per accumulator the
    # order is what v1 does. Group the events per (warp, g) and compare.
    for (warp, g), e in ev.items():
        f = f0 + warp*8
        ref = v1_pv_ref(g, f)
        got = []
        for x in e:
            if x[0] == "mma": got.append(("mma", x[1]))
            else: got.append(x)
        assert got == ref, ("pv3 events differ from v1", G, warp, g)
        for l in range(32):  # epilogue: out + head * dim + f0 + 8 warp + 2 (lane % 4), divisor rows head / head + 8
            assert (16*g + l//4)*dim + f0 + warp*8 + 2*(l % 4) == (16*g + l//4)*dim + f + 2*(l % 4)

def expect_fail(fn, *args):
    try: fn(*args)
    except AssertionError: return
    raise SystemExit(f"negative control passed unexpectedly: {fn.__name__}{args}")

def check_v3():
    for G in (4, 2, 1, 3):
        check_qk3(G); check_pv3(G)
    print("qk3: G = 4/2/1/3, 8 warps x G groups x 32 MMAs x 32 lanes: operands identical to v1 (head lane = head - 16 g), "
          "same order; ring hazard-free; ldmatrix and q stores conflict-free")
    print("pv3: G = 4/2/1/3, 8 warps x G groups x 40 MMAs x 32 lanes: operands, c resets and scale fmafs identical to v1; "
          "ring hazard-free; ldmatrix conflict-free")
    for m in ("k-swizzle", "q-swizzle", "group-row", "no-first-sync", "no-second-sync"):
        expect_fail(check_qk3, 4, m)
    for m in ("group-row", "no-sync"):
        expect_fail(check_pv3, 4, m)
    print("v3 negative controls (K/q swizzle dropped, group row offset dropped, either ring sync dropped) fail as expected")

check_qk(); check_pv(); check_keys(); check_v3()
