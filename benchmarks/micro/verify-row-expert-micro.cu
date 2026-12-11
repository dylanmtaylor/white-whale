// WW_EXPERT_FLAT (O1 of docs/notes/verify-row-cost-2026-12-11.md) model-free microbench:
// the decode expert projections as launched today (`project`, grid tiles x jobs x splits)
// against the flat grid (`project_flat`), on one card, with synthetic EXL3 experts.
// Plan: benchmarks/harness/plans/verify-row-kernel-bracket.md, Part B (bar, commands, output).
//
// - 64 distinct expert copies (13.3 MB each, 852 MB) rotate between launches, so every launch
//   streams its weights from DRAM (the L2 holds ~9 experts).
// - Job sets: (a) a sweep of 1..30 jobs with 1, 1, 2, 3 rows per job (the nsys distribution of
//   the note, section 1) for the per-job fit; (b) five verify-row configurations, 3/6/8/12/18
//   verified rows: 3 x rows routes per card per layer (top-6, parity split) over the measured
//   distinct experts per card per layer, (240 + 113 x rows) / 86 (note, section 1: 6.9 at 3.15
//   rows, 13.4 at 8.14).
// - Variants: `stock` (project's grid), `flat` (the engine's flat_grid: every CTA runs
//   ceil(items / capacity) or one fewer items), `flat_min` (grid = min(items, capacity), the
//   literal reading of the note's O1 row; the strided loop then reproduces the hardware's
//   wave tail, shown for comparison only).
// - Identity: the fp32 partials of every variant are memcmp'd against `stock` on every job set
//   (outputs poisoned with different bytes before each run).
// - Timing: per launch with events, interleaved variants (A/B/C per repetition), median of 200. A short
//   `hold` kernel precedes each timed pair so both launches are queued before the start event runs
//   (GPU time only, comparable with the note's nsys kernel durations).
// - `flat` mirrors the engine's `launch_flat`: a projection within one wave (per == 1) runs `project`.
// - Copy probe: 1 GiB device-to-device cudaMemcpy, same session.
//
// Output (one record per line, space-separated key=value; see the plan for the reading):
//   device name=... sms=... capacity_gu=... capacity_down=...
//   copy_probe gib=1 ms=... gbps=... (bytes copied / s; read + write = 2x)
//   identity set=... variant=... gu=identical|DIFFERENT down=identical|DIFFERENT
//   launch set=... jobs=... rows=... variant=... proj=gu|down us_med=... us_p10=... us_p90=... tbps=...
//   pass set=... jobs=... rows=... variant=... us_med=... (gate/up + down medians)
//   fit variant=... proj=gu|down|pass fixed_us=... per_job_us=... (least squares over the sweep)
//   verdict marginal_us=... fixed_us=... identical=yes|no bar=marginal<=8.05,fixed<=7 -> PASS|FAIL
// Exit status: 0 = ran (verdict printed), 2 = wrong device, 3 = partials differ, 4 = degenerate output.
#include "moe.cu"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define OK(expr) do { auto err = (expr); if (err != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(err)); std::exit(1); } } while (0)

// moe.cu's host entry points reference these engine symbols; the microbench launches kernels
// directly and never calls those entry points.
thread_local cudaStream_t ds_capture_streams[16];
thread_local int ds_prompt_lane = -1;
extern "C" int ds_prompt_lane_check(int) { return 0; }
bool ds_async_transients() { return false; }
bool ds_track_streams() { return false; }
std::mutex &ds_lifetime_mutex() { static std::mutex m; return m; }
cudaError_t ds_create_stream(cudaStream_t *stream, unsigned flags) { return cudaStreamCreateWithFlags(stream, flags); }
cudaError_t ds_destroy_stream(cudaStream_t stream) { return cudaStreamDestroy(stream); }
void ds_pool_free(int, void *ptr) { cudaFree(ptr); }
extern "C" {
int ds_dg_capturing() { return 0; }
void ds_free(int, void *ptr) { cudaFree(ptr); }
int ds_collect_plain_pressure(int) { return 0; }
void ds_prompt_lanes_note_fenced_free() {}
int ds_hop_push(int, int, int, int, const void *const *, const unsigned long long *, const unsigned long long *) { return int(cudaErrorNotSupported); }
int ds_hop_wait(int, int) { return int(cudaErrorNotSupported); }
int ds_hop_signal(int, int) { return int(cudaErrorNotSupported); }
void *ds_hop_landing(int, int) { return nullptr; }
unsigned long long ds_hop_capacity(int, int) { return 0; }
}

namespace {
template <class T> T *allocate(size_t n) { T *out; OK(cudaMalloc(&out, n * sizeof(T))); return out; }
__global__ void pattern(uint32_t *dst, size_t words, uint32_t salt) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < words) { uint32_t z = uint32_t(i) ^ salt; z ^= z >> 16; z *= 0x045d9f3bu; z ^= z >> 16; z *= 0x045d9f3bu; z ^= z >> 16; dst[i] = z; }
}
constexpr int COPIES = 64, SPLITS = 8, REPS = 200;
struct Set { std::string name; int verified_rows; std::vector<int> rows_per_job; };
struct Variant { const char *name; int kind; };  // 0 stock, 1 flat (engine), 2 flat_min
const Variant VARIANTS[] = {{"stock", 0}, {"flat", 1}, {"flat_min", 2}};

int capacity_of(const void *kernel) {
    int dev = 0, per_sm = 0, sms = 0;
    OK(cudaGetDevice(&dev));
    OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, 128, 0));
    OK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    return per_sm * sms;
}
int grid_for(int kind, int items, int capacity) {
    if (kind == 1) return flat_grid(items, capacity).grid;
    return std::min(items, capacity);
}
// Holds the stream ~80 us so the timed launches are queued before their start event runs: the
// event pairs then measure GPU time only, not the host's launch submission after a sync.
__global__ void hold() {
    const long long start = clock64();
    while (clock64() - start < 200000) {}
}
void launch(int kind, bool down, const Job *jobs, int njobs, const half *x, float *out, int rows, int cap_gu,
            int cap_down) {
    // The engine's `launch_flat`: work within one wave launches `project` with its own grid.
    if (kind == 1 && flat_grid((down ? H : I) / 64 * njobs * (down ? 1 : 2) * SPLITS, down ? cap_down : cap_gu).per <= 1)
        kind = 0;
    if (!down) {
        const int items = (I / 64) * njobs * 2 * SPLITS;
        if (kind == 0)
            project<Gate, false, true, true><<<dim3(I / 64, njobs, 2 * SPLITS), 128>>>(jobs, x, out, rows, SPLITS);
        else
            project_flat<Gate, false, true, true><<<grid_for(kind, items, cap_gu), 128>>>(jobs, x, out, rows, SPLITS,
                                                                                       I / 64, njobs, items);
    } else {
        const int items = (H / 64) * njobs * SPLITS;
        if (kind == 0)
            project<Down, false, false, true><<<dim3(H / 64, njobs, SPLITS), 128>>>(jobs, x, out, rows, SPLITS);
        else
            project_flat<Down, false, false, true><<<grid_for(kind, items, cap_down), 128>>>(jobs, x, out, rows,
                                                                                         SPLITS, H / 64, njobs, items);
    }
}
double median(std::vector<float> v, double q = 0.5) {
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, size_t(q * (v.size() - 1) + 0.5))];
}
// Least squares t = a + b * jobs.
std::pair<double, double> fit(const std::vector<std::pair<double, double>> &pts) {
    double n = pts.size(), sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (auto [x, y] : pts) { sx += x; sy += y; sxx += x * x; sxy += x * y; }
    const double b = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    return {(sy - b * sx) / n, b};
}
}  // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    OK(cudaGetDeviceProperties(&prop, dev));
    if (!std::strstr(prop.name, "RTX PRO 6000") || prop.major != 12) {
        std::fprintf(stderr, "needs an RTX PRO 6000 Blackwell (got %s, sm_%d%d)\n", prop.name, prop.major, prop.minor);
        return 2;
    }
    OK(cudaSetDevice(dev));
    const int cap_gu = capacity_of(reinterpret_cast<const void *>(project_flat<Gate, false, true, true>));
    const int cap_down = capacity_of(reinterpret_cast<const void *>(project_flat<Down, false, false, true>));
    std::printf("device name=\"%s\" sms=%d capacity_gu=%d capacity_down=%d\n", prop.name, prop.multiProcessorCount,
                cap_gu, cap_down);

    // Copy probe.
    {
        const size_t bytes = size_t(1) << 30;
        char *a = allocate<char>(bytes), *b = allocate<char>(bytes);
        OK(cudaMemset(a, 1, bytes));
        cudaEvent_t s, e;
        OK(cudaEventCreate(&s)); OK(cudaEventCreate(&e));
        OK(cudaMemcpy(b, a, bytes, cudaMemcpyDeviceToDevice));
        std::vector<float> ms;
        for (int r = 0; r < 5; ++r) {
            OK(cudaEventRecord(s)); OK(cudaMemcpy(b, a, bytes, cudaMemcpyDeviceToDevice)); OK(cudaEventRecord(e));
            OK(cudaEventSynchronize(e));
            float t; OK(cudaEventElapsedTime(&t, s, e)); ms.push_back(t);
        }
        const double t = median(ms);
        std::printf("copy_probe gib=1 ms=%.3f gbps=%.1f\n", t, double(bytes) / (t * 1e6));
        OK(cudaEventDestroy(s)); OK(cudaEventDestroy(e)); OK(cudaFree(a)); OK(cudaFree(b));
    }

    // Expert copies (only the trellis words matter to `project`).
    char *weights = allocate<char>(size_t(COPIES) * EXPERT);
    const size_t words = size_t(COPIES) * EXPERT / 4;
    pattern<<<unsigned((words + 255) / 256), 256>>>(reinterpret_cast<uint32_t *>(weights), words, 0x24988aa3u);
    OK(cudaGetLastError());

    // Job sets.
    std::vector<Set> sets;
    for (int nj = 1; nj <= 30; ++nj) {
        Set s{"sweep" + std::to_string(nj), 0, {}};
        const int pattern_rows[4] = {1, 1, 2, 3};
        for (int j = 0; j < nj; ++j) s.rows_per_job.push_back(pattern_rows[j % 4]);
        sets.push_back(s);
    }
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    auto next = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    for (int r : {3, 6, 8, 12, 18}) {
        const int jobs = int(std::lround((240.0 + 113.0 * r) / 86.0));
        const int routes = 3 * r;
        Set s{"rows" + std::to_string(r), r, std::vector<int>(jobs, 1)};
        for (int extra = routes - jobs; extra > 0; --extra) {
            // Skewed: a few experts carry several rows (min 16 per job).
            int j = int(next() % uint64_t(jobs));
            if (next() % 2) j = int(next() % uint64_t(std::max(1, jobs / 3)));
            if (s.rows_per_job[j] < 16) ++s.rows_per_job[j]; else ++extra;
        }
        sets.push_back(s);
    }

    bool identical = true;
    std::vector<std::pair<double, double>> pts[3][3];  // [variant][gu, down, pass]
    cudaEvent_t ev[3];
    for (auto &e : ev) OK(cudaEventCreate(&e));
    for (const Set &set : sets) {
        const int nj = int(set.rows_per_job.size());
        int rows = 0;
        for (int c : set.rows_per_job) rows += c;
        // Rotations: launch i uses experts (i * nj + j) mod COPIES, so consecutive launches read
        // disjoint experts while 2 * nj <= COPIES.
        const int rotations = 8;
        std::vector<Job> host(size_t(rotations) * nj);
        for (int r = 0; r < rotations; ++r) {
            int begin = 0;
            for (int j = 0; j < nj; ++j) {
                host[size_t(r) * nj + j] = {weights + size_t((r * nj + j) % COPIES) * EXPERT, begin, set.rows_per_job[j]};
                begin += set.rows_per_job[j];
            }
        }
        Job *jobs = allocate<Job>(host.size());
        OK(cudaMemcpy(jobs, host.data(), host.size() * sizeof(Job), cudaMemcpyHostToDevice));
        std::vector<half> input(size_t(2) * rows * H);
        for (size_t i = 0; i < input.size(); ++i) input[i] = __float2half(float(int(i * 47 % 251) - 125) / 97);
        half *x = allocate<half>(input.size());
        OK(cudaMemcpy(x, input.data(), input.size() * 2, cudaMemcpyHostToDevice));
        const size_t elems_gu = size_t(2 * SPLITS) * rows * I, elems_down = size_t(SPLITS) * rows * H;
        float *out = allocate<float>(std::max(elems_gu, elems_down));

        // Identity against `stock`, both projections.
        for (int proj = 0; proj < 2; ++proj) {
            const size_t elems = proj ? elems_down : elems_gu;
            std::vector<float> gold(elems), got(elems);
            OK(cudaMemset(out, 0x5b, elems * 4));
            launch(0, proj, jobs, nj, x, out, rows, cap_gu, cap_down);
            OK(cudaMemcpy(gold.data(), out, elems * 4, cudaMemcpyDeviceToHost));
            if (std::none_of(gold.begin(), gold.end(), [](float v) { return v != 0 && std::isfinite(v); })) return 4;
            for (const Variant &v : VARIANTS) {
                if (v.kind == 0) continue;
                OK(cudaMemset(out, 0xa5, elems * 4));
                launch(v.kind, proj, jobs, nj, x, out, rows, cap_gu, cap_down);
                OK(cudaMemcpy(got.data(), out, elems * 4, cudaMemcpyDeviceToHost));
                const bool same = !std::memcmp(got.data(), gold.data(), elems * 4);
                identical &= same;
                std::printf("identity set=%s variant=%s %s=%s\n", set.name.c_str(), v.name, proj ? "down" : "gu",
                            same ? "identical" : "DIFFERENT");
            }
        }

        // Timing: per repetition each variant runs gate/up then down on the next rotation.
        std::vector<float> t[3][2];
        for (int rep = 0; rep < REPS + 5; ++rep) {
            for (int k = 0; k < 3; ++k) {
                const Variant &v = VARIANTS[(rep + k) % 3];
                const Job *jr = jobs + size_t((rep * 3 + k) % rotations) * nj;
                hold<<<1, 1>>>();
                OK(cudaEventRecord(ev[0]));
                launch(v.kind, false, jr, nj, x, out, rows, cap_gu, cap_down);
                OK(cudaEventRecord(ev[1]));
                launch(v.kind, true, jr, nj, x, out, rows, cap_gu, cap_down);
                OK(cudaEventRecord(ev[2]));
                OK(cudaEventSynchronize(ev[2]));
                if (rep < 5) continue;  // warm-up
                float a, b;
                OK(cudaEventElapsedTime(&a, ev[0], ev[1]));
                OK(cudaEventElapsedTime(&b, ev[1], ev[2]));
                t[v.kind][0].push_back(a * 1000);
                t[v.kind][1].push_back(b * 1000);
            }
        }
        for (const Variant &v : VARIANTS) {
            double pass = 0;
            for (int proj = 0; proj < 2; ++proj) {
                const double med = median(t[v.kind][proj]);
                const double bytes = double(nj) * (proj ? 1 : 2) * TRELLIS;
                pass += med;
                std::printf("launch set=%s jobs=%d rows=%d variant=%s proj=%s us_med=%.2f us_p10=%.2f us_p90=%.2f tbps=%.3f\n",
                            set.name.c_str(), nj, rows, v.name, proj ? "down" : "gu", med, median(t[v.kind][proj], 0.1),
                            median(t[v.kind][proj], 0.9), bytes / (med * 1e6));
                if (set.verified_rows == 0) pts[v.kind][proj].push_back({double(nj), med});
            }
            std::printf("pass set=%s jobs=%d rows=%d variant=%s us_med=%.2f\n", set.name.c_str(), nj, rows, v.name, pass);
            if (set.verified_rows == 0) pts[v.kind][2].push_back({double(nj), pass});
        }
        OK(cudaFree(out)); OK(cudaFree(x)); OK(cudaFree(jobs));
    }
    double marginal = 0, fixed = 0;
    for (const Variant &v : VARIANTS) {
        const char *names[3] = {"gu", "down", "pass"};
        for (int p = 0; p < 3; ++p) {
            const auto [a, b] = fit(pts[v.kind][p]);
            std::printf("fit variant=%s proj=%s fixed_us=%.2f per_job_us=%.3f\n", v.name, names[p], a, b);
            if (v.kind == 1 && p == 2) { fixed = a; marginal = b; }
        }
    }
    const bool pass = identical && marginal <= 8.05 && fixed <= 7.0;
    std::printf("verdict marginal_us=%.3f fixed_us=%.2f identical=%s bar=marginal<=8.05,fixed<=7 -> %s\n", marginal,
                fixed, identical ? "yes" : "no", pass ? "PASS" : "FAIL");
    for (auto &e : ev) OK(cudaEventDestroy(e));
    OK(cudaFree(weights));
    return identical ? 0 : 3;
}
