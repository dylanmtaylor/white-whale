// PCIe audit micro-benchmark (docs/notes/pcie-nvme-bandwidth-audit-2026-12-13.md, section 5).
// Model-free: allocates its own buffers, reads no checkpoint, touches no engine code.
// Every case models one transfer path of the engine with its real sizes; the note's
// table says which engine call each case stands for.
//
// Build (CPU only, ~20 s):
//   nvcc -O2 -std=c++17 -arch=sm_120 -o /tmp/pcie-bw benchmarks/micro/pcie-bandwidth-20261213.cu
// Run (production stopped; the two inference GPUs as devices 0 and 1; ~3-5 min):
//   CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 1,2 --query-gpu=uuid --format=csv,noheader | paste -sd,) \
//     /tmp/pcie-bw | tee pcie-bw.txt
// Optional argument: a case filter substring (e.g. `ring`, `install`).
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static const size_t EXPERT = 13315584;          // SLOT_BYTES: one full expert slot (nsys: 13,315,584 B copies)
static const size_t DRAFT_A = 13271040;         // drafter expert miss, pageable part 1 (nsys stream 15)
static const size_t DRAFT_B = 44544;            // part 2
static const size_t SNAPSHOT = 722800000;       // one ~401k-token prefix snapshot (context-restore note)
static const size_t LOGITS9 = 2327040;          // 9 rows x 64,640 f32: half-vocab logits (split gather / spec feed)
static const char *filter = nullptr;

static bool want(const char *name) { return !filter || std::strstr(name, filter); }
static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// A kernel that reads `bytes` of a slot (the consumer of an uploaded expert).
__global__ void consume(const uint4 *p, size_t n, unsigned *sink) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) acc ^= p[i].x;
    if (acc == 0x12345678u) atomicAdd(sink, 1u);
}
// A busy kernel of about `us` microseconds (stands for attention / router work).
__global__ void spin(long long cycles) {
    long long t0 = clock64();
    while (clock64() - t0 < cycles) {}
}
// SM stores into peer memory (the hop push model: kernels write the peer's landing).
__global__ void peer_store(uint4 *dst, const uint4 *src, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) dst[i] = src[i];
}

static long long cycles_for_us(int dev, double us) {
    int khz = 0;
    CK(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev));
    return (long long)(us * khz / 1000.0);
}

struct Timer {
    cudaEvent_t a, b;
    Timer() { CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); }
    void start(cudaStream_t s) { CK(cudaEventRecord(a, s)); }
    float stop(cudaStream_t s) { CK(cudaEventRecord(b, s)); CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms, a, b)); return ms; }
};

static void report(const char *name, size_t bytes, int reps, double ms) {
    double per = ms / reps;
    std::printf("%-58s %12zu B x %-4d %9.3f us/copy %8.2f GB/s\n", name, bytes, reps, per * 1e3, bytes / (per * 1e6));
}

// ---- cases ---------------------------------------------------------------

static void props(int ndev) {
    for (int d = 0; d < ndev; ++d) {
        cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, d));
        int engines = 0; CK(cudaDeviceGetAttribute(&engines, cudaDevAttrAsyncEngineCount, d));
        std::printf("device %d: %s pci %04x:%02x:%02x asyncEngineCount=%d\n", d, p.name, p.pciDomainID, p.pciBusID,
                    p.pciDeviceID, engines);
    }
    if (ndev > 1) {
        int a = 0, b = 0; CK(cudaDeviceCanAccessPeer(&a, 0, 1)); CK(cudaDeviceCanAccessPeer(&b, 1, 0));
        std::printf("peer access 0->1 %d, 1->0 %d\n", a, b);
    }
}

// 1. H2D / D2H sweep: pinned (portable, as ds_cold_alloc), pageable (pre-touched malloc), registered.
static void sweep(int dev) {
    if (!want("sweep")) return;
    CK(cudaSetDevice(dev));
    const size_t sizes[] = {256, 4096, 65536, 1 << 20, LOGITS9, EXPERT, 64u << 20};
    const size_t maxb = 64u << 20;
    void *d; CK(cudaMalloc(&d, maxb));
    void *pin; CK(cudaHostAlloc(&pin, maxb, cudaHostAllocPortable));
    char *page = (char *)std::malloc(maxb); std::memset(page, 1, maxb);
    char *reg = (char *)std::aligned_alloc(4096, maxb); std::memset(reg, 2, maxb);
    CK(cudaHostRegister(reg, maxb, cudaHostRegisterPortable));
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    Timer t;
    struct Src { const char *name; void *p; } srcs[] = {{"pinned", pin}, {"pageable", page}, {"registered", reg}};
    for (auto &src : srcs)
        for (size_t b : sizes) {
            int reps = b <= 65536 ? 2000 : b <= (4u << 20) ? 200 : 40;
            for (int dir = 0; dir < 2; ++dir) {
                CK(cudaMemcpyAsync(dir ? src.p : d, dir ? d : src.p, b, dir ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, s));
                CK(cudaStreamSynchronize(s));
                t.start(s);
                for (int i = 0; i < reps; ++i)
                    CK(cudaMemcpyAsync(dir ? src.p : d, dir ? d : src.p, b, dir ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, s));
                float ms = t.stop(s);
                char name[96]; std::snprintf(name, sizeof name, "dev%d sweep %s %s", dev, dir ? "D2H" : "H2D", src.name);
                report(name, b, reps, ms);
            }
        }
    CK(cudaHostUnregister(reg)); std::free(reg); std::free(page);
    CK(cudaFreeHost(pin)); CK(cudaFree(d)); CK(cudaStreamDestroy(s));
}

// 2. One layer's cold set through the ring (ds_cold_stage): n experts on one copy stream,
//    the consumer waits (a) for all copies (today's single `copied` event) or (b) per expert;
//    (c) the same after a 1.3 ms "attention" kernel that the copies could have overlapped (prefetch).
static void ring(int dev, int n) {
    if (!want("ring")) return;
    CK(cudaSetDevice(dev));
    char *slots; CK(cudaMalloc(&slots, size_t(n) * EXPERT));
    char *host; CK(cudaHostAlloc(&host, size_t(n) * EXPERT, cudaHostAllocPortable));
    std::memset(host, 3, size_t(n) * EXPERT);
    unsigned *sink; CK(cudaMalloc(&sink, 4));
    cudaStream_t copy, comp; CK(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&comp, cudaStreamNonBlocking));
    std::vector<cudaEvent_t> ev(n); for (auto &e : ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    Timer t;
    const size_t words = EXPERT / 16;
    long long attn = cycles_for_us(dev, 1300);
    for (int mode = 0; mode < 4; ++mode) {
        double best = 1e9;
        for (int rep = 0; rep < 5; ++rep) {
            CK(cudaDeviceSynchronize());
            t.start(comp);
            if (mode == 3) spin<<<1, 1, 0, comp>>>(attn);           // attention first, copies issued alongside
            cudaEvent_t start; CK(cudaEventCreateWithFlags(&start, cudaEventDisableTiming));
            CK(cudaEventRecord(start, comp));
            if (mode != 3) CK(cudaStreamWaitEvent(copy, start, 0));
            if (mode == 2) { spin<<<1, 1, 0, comp>>>(attn); CK(cudaEventRecord(start, comp)); CK(cudaStreamWaitEvent(copy, start, 0)); }
            for (int i = 0; i < n; ++i) {
                CK(cudaMemcpyAsync(slots + size_t(i) * EXPERT, host + size_t(i) * EXPERT, EXPERT, cudaMemcpyHostToDevice, copy));
                CK(cudaEventRecord(ev[i], copy));
            }
            for (int i = 0; i < n; ++i) {
                CK(cudaStreamWaitEvent(comp, ev[mode == 0 ? n - 1 : i], 0));
                consume<<<188, 256, 0, comp>>>((const uint4 *)(slots + size_t(i) * EXPERT), words, sink);
            }
            float ms = t.stop(comp);
            CK(cudaEventDestroy(start));
            if (ms < best) best = ms;
        }
        const char *names[] = {"wait-all (today)", "per-expert events", "attention then copies (today's order)",
                               "copies overlap attention (prefetch)"};
        std::printf("dev%d ring n=%d %-40s %8.3f ms  %6.2f GB/s of expert bytes\n", dev, n, names[mode], best,
                    n * EXPERT / (best * 1e6));
    }
    for (auto e : ev) CK(cudaEventDestroy(e));
    CK(cudaFreeHost(host)); CK(cudaFree(slots)); CK(cudaFree(sink));
    CK(cudaStreamDestroy(copy)); CK(cudaStreamDestroy(comp));
}

// 3. Concurrency: same-direction 2 streams, duplex H2D || D2H, and both GPUs uploading at once.
static void concurrency(int ndev) {
    if (!want("conc")) return;
    const int n = 16;
    std::vector<char *> d(ndev), hp(ndev), hd(ndev);
    for (int g = 0; g < ndev; ++g) {
        CK(cudaSetDevice(g));
        CK(cudaMalloc(&d[g], 2 * n * EXPERT));
        CK(cudaHostAlloc(&hp[g], n * EXPERT, cudaHostAllocPortable)); std::memset(hp[g], 4, n * EXPERT);
        CK(cudaHostAlloc(&hd[g], n * EXPERT, cudaHostAllocPortable));
    }
    auto run = [&](const char *name, int gpus, int h2d_streams, bool d2h) {
        std::vector<std::vector<cudaStream_t>> st(gpus);
        for (int g = 0; g < gpus; ++g) {
            CK(cudaSetDevice(g));
            st[g].resize(h2d_streams + 1);
            for (auto &s : st[g]) CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        }
        for (int g = 0; g < gpus; ++g) { CK(cudaSetDevice(g)); CK(cudaDeviceSynchronize()); }
        double t0 = now_s();
        for (int g = 0; g < gpus; ++g) {
            CK(cudaSetDevice(g));
            for (int i = 0; i < n; ++i)
                CK(cudaMemcpyAsync(d[g] + size_t(i) * EXPERT, hp[g] + size_t(i) * EXPERT, EXPERT, cudaMemcpyHostToDevice,
                                   st[g][i % h2d_streams]));
            if (d2h)
                for (int i = 0; i < n; ++i)
                    CK(cudaMemcpyAsync(hd[g] + size_t(i) * EXPERT, d[g] + size_t(n + i) * EXPERT, EXPERT,
                                       cudaMemcpyDeviceToHost, st[g][h2d_streams]));
        }
        for (int g = 0; g < gpus; ++g) { CK(cudaSetDevice(g)); CK(cudaDeviceSynchronize()); }
        double s = now_s() - t0;
        double h2d = double(gpus) * n * EXPERT, tot = h2d * (d2h ? 2 : 1);
        std::printf("%-58s %8.3f ms  H2D %6.2f GB/s  total %6.2f GB/s\n", name, s * 1e3, h2d / s / 1e9, tot / s / 1e9);
        for (int g = 0; g < gpus; ++g) { CK(cudaSetDevice(g)); for (auto s2 : st[g]) CK(cudaStreamDestroy(s2)); }
    };
    for (int rep = 0; rep < 2; ++rep) {
        run("conc 1 GPU, 1 H2D stream (ring today)", 1, 1, false);
        run("conc 1 GPU, 2 H2D streams", 1, 2, false);
        run("conc 1 GPU, H2D || D2H (duplex)", 1, 1, true);
        if (ndev > 1) {
            run("conc 2 GPUs, 1 H2D stream each (both links)", 2, 1, false);
            run("conc 2 GPUs, H2D || D2H each", 2, 1, true);
        }
    }
    for (int g = 0; g < ndev; ++g) { CK(cudaSetDevice(g)); CK(cudaFree(d[g])); CK(cudaFreeHost(hp[g])); CK(cudaFreeHost(hd[g])); }
}

// 4. Portable pinned memory allocated under device 0, copied to device 1 (nsys labels it
//    "PtoP pinned->device"): same rate as a buffer allocated under device 1?
static void portable(int ndev) {
    if (ndev < 2 || !want("portable")) return;
    char *a, *b, *d;
    CK(cudaSetDevice(0)); CK(cudaHostAlloc(&a, EXPERT * 8, cudaHostAllocPortable));
    CK(cudaSetDevice(1)); CK(cudaHostAlloc(&b, EXPERT * 8, cudaHostAllocPortable)); CK(cudaMalloc(&d, EXPERT * 8));
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    Timer t;
    for (auto [name, src] : {std::pair<const char *, char *>{"portable pinned from dev0 ctx -> dev1", a}, {"portable pinned from dev1 ctx -> dev1", b}}) {
        CK(cudaMemcpyAsync(d, src, EXPERT, cudaMemcpyHostToDevice, s)); CK(cudaStreamSynchronize(s));
        t.start(s);
        for (int r = 0; r < 5; ++r)
            for (int i = 0; i < 8; ++i) CK(cudaMemcpyAsync(d + i * EXPERT, src + i * EXPERT, EXPERT, cudaMemcpyHostToDevice, s));
        report(name, EXPERT, 40, t.stop(s));
    }
    CK(cudaStreamDestroy(s)); CK(cudaFree(d)); CK(cudaFreeHost(a)); CK(cudaFreeHost(b));
}

// 5. Peer: cudaMemcpyPeerAsync one way and both ways; SM stores into peer memory (hop pushes).
static void peer(int ndev) {
    if (ndev < 2 || !want("peer")) return;
    const size_t maxb = 128u << 20;
    char *a, *b, *a2, *b2;
    CK(cudaSetDevice(0)); cudaDeviceEnablePeerAccess(1, 0); cudaGetLastError(); CK(cudaMalloc(&a, maxb)); CK(cudaMalloc(&a2, maxb));
    CK(cudaSetDevice(1)); cudaDeviceEnablePeerAccess(0, 0); cudaGetLastError(); CK(cudaMalloc(&b, maxb)); CK(cudaMalloc(&b2, maxb));
    cudaStream_t s0, s1;
    CK(cudaSetDevice(0)); CK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CK(cudaSetDevice(1)); CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    const size_t sizes[] = {4096, 65536, 166854, 1 << 20, LOGITS9, 13u << 20, 126u << 20};
    for (size_t sz : sizes) {
        int reps = sz <= (1u << 20) ? 1000 : sz <= (16u << 20) ? 100 : 10;
        CK(cudaSetDevice(0)); Timer t;
        t.start(s0);
        for (int i = 0; i < reps; ++i) CK(cudaMemcpyPeerAsync(b, 1, a, 0, sz, s0));
        report("peer 0->1 cudaMemcpyPeerAsync", sz, reps, t.stop(s0));
        // both directions at once (wall clock)
        CK(cudaDeviceSynchronize()); CK(cudaSetDevice(1)); CK(cudaDeviceSynchronize());
        double t0 = now_s();
        for (int i = 0; i < reps; ++i) {
            CK(cudaSetDevice(0)); CK(cudaMemcpyPeerAsync(b2, 1, a, 0, sz, s0));
            CK(cudaSetDevice(1)); CK(cudaMemcpyPeerAsync(a2, 0, b, 1, sz, s1));
        }
        CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(s0)); CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(s1));
        double s = now_s() - t0;
        std::printf("%-58s %12zu B x %-4d %9.3f us/pair  %8.2f GB/s both ways\n", "peer 0<->1 bidirectional", sz, reps,
                    s / reps * 1e6, 2.0 * sz * reps / s / 1e9);
    }
    for (size_t sz : {size_t(147456), size_t(983040), size_t(8u << 20)}) {
        CK(cudaSetDevice(0)); Timer t; int reps = 500;
        t.start(s0);
        for (int i = 0; i < reps; ++i) peer_store<<<188, 256, 0, s0>>>((uint4 *)b, (const uint4 *)a, sz / 16);
        report("peer 0->1 SM stores (hop push model)", sz, reps, t.stop(s0));
    }
    CK(cudaSetDevice(0)); CK(cudaFree(a)); CK(cudaFree(a2)); CK(cudaStreamDestroy(s0));
    CK(cudaSetDevice(1)); CK(cudaFree(b)); CK(cudaFree(b2)); CK(cudaStreamDestroy(s1));
}

// 6. Small uploads between kernels: in-order on the compute stream vs a copy stream + event
//    (the WW_UPLOAD_STREAM trade): cost per kernel -> 256 B copy -> kernel round.
static void small(int dev) {
    if (!want("small")) return;
    CK(cudaSetDevice(dev));
    char *d; CK(cudaMalloc(&d, 1 << 20));
    char *h; CK(cudaHostAlloc(&h, 1 << 20, cudaHostAllocPortable));
    cudaStream_t s, c; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&c, cudaStreamNonBlocking));
    cudaEvent_t e; CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    long long k = cycles_for_us(dev, 5);
    const int reps = 2000;
    Timer t;
    for (int mode = 0; mode < 3; ++mode) {
        CK(cudaDeviceSynchronize());
        t.start(s);
        for (int i = 0; i < reps; ++i) {
            spin<<<1, 32, 0, s>>>(k);
            if (mode == 1) CK(cudaMemcpyAsync(d + (i % 64) * 256, h + (i % 64) * 256, 256, cudaMemcpyHostToDevice, s));
            if (mode == 2) {
                CK(cudaMemcpyAsync(d + (i % 64) * 256, h + (i % 64) * 256, 256, cudaMemcpyHostToDevice, c));
                CK(cudaEventRecord(e, c)); CK(cudaStreamWaitEvent(s, e, 0));
            }
        }
        float ms = t.stop(s);
        const char *names[] = {"5 us kernels back to back", "+ 256 B H2D in order (legacy upload)", "+ 256 B H2D on copy stream + event"};
        std::printf("dev%d small %-48s %8.2f us per round\n", dev, names[mode], ms * 1e3 / reps);
    }
    CK(cudaEventDestroy(e)); CK(cudaStreamDestroy(s)); CK(cudaStreamDestroy(c)); CK(cudaFree(d)); CK(cudaFreeHost(h));
}

// 7. Prefix-snapshot install (722.8 MB): today's synchronous pageable cudaMemcpy per component vs a pinned
//    64 MiB double-buffered ring (host memcpy || DMA) vs cudaHostRegister of the image (+ registration cost);
//    then six snapshots split 60/40 over both GPUs concurrently through the ring.
static double ring_install(int dev, char *dst, const char *src, size_t bytes, char *pin[2], cudaStream_t s, cudaEvent_t ev[2]) {
    const size_t slot = 64u << 20;
    CK(cudaSetDevice(dev));
    double t0 = now_s();
    for (size_t off = 0, i = 0; off < bytes; off += slot, ++i) {
        size_t n = std::min(slot, bytes - off);
        CK(cudaEventSynchronize(ev[i & 1]));
        std::memcpy(pin[i & 1], src + off, n);
        CK(cudaMemcpyAsync(dst + off, pin[i & 1], n, cudaMemcpyHostToDevice, s));
        CK(cudaEventRecord(ev[i & 1], s));
    }
    CK(cudaStreamSynchronize(s));
    return now_s() - t0;
}
static void install(int ndev) {
    if (!want("install")) return;
    const size_t bytes = SNAPSHOT, comp = 92u << 20;   // ~8 components per snapshot
    char *img = (char *)std::aligned_alloc(4096, bytes); std::memset(img, 5, bytes);
    std::vector<char *> d(ndev); std::vector<char *> pin(2 * ndev); std::vector<cudaStream_t> s(ndev);
    std::vector<cudaEvent_t> ev(2 * ndev);
    for (int g = 0; g < ndev; ++g) {
        CK(cudaSetDevice(g)); CK(cudaMalloc(&d[g], bytes)); CK(cudaStreamCreateWithFlags(&s[g], cudaStreamNonBlocking));
        for (int i = 0; i < 2; ++i) { CK(cudaHostAlloc(&pin[2 * g + i], 64u << 20, cudaHostAllocPortable)); CK(cudaEventCreate(&ev[2 * g + i])); }
    }
    for (int rep = 0; rep < 2; ++rep) {
        CK(cudaSetDevice(0));
        double t0 = now_s();
        for (size_t off = 0; off < bytes; off += comp) CK(cudaMemcpy(d[0] + off, img + off, std::min(comp, bytes - off), cudaMemcpyHostToDevice));
        double a = now_s() - t0;
        std::printf("install 1 snapshot, sync pageable cudaMemcpy (today)        %8.1f ms %6.2f GB/s\n", a * 1e3, bytes / a / 1e9);
        double b = ring_install(0, d[0], img, bytes, &pin[0], s[0], &ev[0]);
        std::printf("install 1 snapshot, pinned 64 MiB double-buffered ring       %8.1f ms %6.2f GB/s\n", b * 1e3, bytes / b / 1e9);
        t0 = now_s();
        CK(cudaHostRegister(img, bytes, cudaHostRegisterPortable));
        double r = now_s() - t0;
        t0 = now_s();
        CK(cudaMemcpyAsync(d[0], img, bytes, cudaMemcpyHostToDevice, s[0])); CK(cudaStreamSynchronize(s[0]));
        double c = now_s() - t0;
        CK(cudaHostUnregister(img));
        std::printf("install 1 snapshot, cudaHostRegister %6.1f ms + async copy   %8.1f ms %6.2f GB/s (copy only)\n", r * 1e3, c * 1e3, bytes / c / 1e9);
        if (ndev > 1) {
            // six snapshots: 2.60 GB on GPU 0, 1.74 GB on GPU 1 (context-restore note 1.1), one thread per GPU
            t0 = now_s();
            std::thread t1([&] { for (int i = 0; i < 6; ++i) ring_install(0, d[0], img, bytes * 6 / 10, &pin[0], s[0], &ev[0]); });
            std::thread t2([&] { for (int i = 0; i < 6; ++i) ring_install(1, d[1], img, bytes * 4 / 10, &pin[2], s[1], &ev[2]); });
            t1.join(); t2.join();
            double w = now_s() - t0;
            std::printf("install 6 snapshots over both GPUs, pinned rings            %8.1f ms %6.2f GB/s\n", w * 1e3, 6.0 * bytes / w / 1e9);
        }
    }
    for (int g = 0; g < ndev; ++g) {
        CK(cudaSetDevice(g)); CK(cudaFree(d[g])); CK(cudaStreamDestroy(s[g]));
        for (int i = 0; i < 2; ++i) { CK(cudaFreeHost(pin[2 * g + i])); CK(cudaEventDestroy(ev[2 * g + i])); }
    }
    std::free(img);
}

// 8. Drafter expert miss: two synchronous pageable cudaMemcpy (ds_moe_upload_parts) vs one pinned async copy.
static void drafter(int dev) {
    if (!want("drafter")) return;
    CK(cudaSetDevice(dev));
    char *d; CK(cudaMalloc(&d, EXPERT));
    char *page = (char *)std::malloc(EXPERT); std::memset(page, 6, EXPERT);
    char *pin; CK(cudaHostAlloc(&pin, EXPERT, cudaHostAllocPortable));
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    for (int rep = 0; rep < 2; ++rep) {
        double t0 = now_s();
        for (int i = 0; i < 20; ++i) {
            CK(cudaMemcpy(d, page, DRAFT_A, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d + DRAFT_A, page + DRAFT_A, DRAFT_B, cudaMemcpyHostToDevice));
        }
        double a = (now_s() - t0) / 20;
        t0 = now_s();
        for (int i = 0; i < 20; ++i) CK(cudaMemcpyAsync(d, pin, EXPERT, cudaMemcpyHostToDevice, s));
        CK(cudaStreamSynchronize(s));
        double b = (now_s() - t0) / 20;
        std::printf("dev%d drafter miss: 2x sync pageable %7.1f us (%5.2f GB/s) | pinned async %7.1f us (%5.2f GB/s)\n",
                    dev, a * 1e6, EXPERT / a / 1e9, b * 1e6, EXPERT / b / 1e9);
    }
    CK(cudaStreamDestroy(s)); CK(cudaFree(d)); CK(cudaFreeHost(pin)); std::free(page);
}

int main(int argc, char **argv) {
    if (argc > 1) filter = argv[1];
    int ndev = 0; CK(cudaGetDeviceCount(&ndev));
    if (ndev > 2) ndev = 2;
    props(ndev);
    for (int g = 0; g < ndev; ++g) sweep(g);
    for (int g = 0; g < ndev; ++g) { ring(g, 18); ring(g, 4); }
    concurrency(ndev);
    portable(ndev);
    peer(ndev);
    for (int g = 0; g < ndev; ++g) small(g);
    install(ndev);
    for (int g = 0; g < ndev; ++g) drafter(g);
    return 0;
}
