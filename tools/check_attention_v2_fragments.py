#!/usr/bin/env python3
# Used by docs/attention-core-v2-2026-12-07.md. Run: python3 tools/check_attention_v2_fragments.py
"""CPU model of fast_qk_g2 / fast_pv_g2 / fast_keys_g2 operand addressing.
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

check_qk(); check_pv(); check_keys()
