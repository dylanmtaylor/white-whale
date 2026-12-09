// Decode-step CUDA graphs (`WW_DECODE_GRAPH=1`, see docs/notes/decode-step-graphs-2026-12-05.md).
//
// A segment of the decode layer is recorded by pointing this thread's
// `ds_capture_streams[device]` (native/stream.cuh) at a private non-blocking
// stream and running the ordinary launch code: every launch, async copy and
// event record already goes through `ds_stream()`. Capture uses
// cudaStreamCaptureModeThreadLocal, so any synchronous or allocating CUDA call
// made by this thread while recording (cudaMalloc, cudaMemcpy, an event
// synchronize) fails and invalidates the capture instead of being baked into
// the graph; the caller then runs the segment eagerly. Replays launch into the
// legacy stream, so they are ordered with the surrounding eager work exactly
// like the kernels they replace.
//
// Strict mode (`WW_DECODE_GRAPH_STRICT`, default 1): the capture stream is a
// *blocking* stream, so a launch that bypasses `ds_stream()` and goes to the
// legacy stream while recording fails with cudaErrorStreamCaptureImplicit and
// invalidates the capture, instead of running once at capture time and being
// silently missing from every replay. This assumes no other host thread
// enqueues legacy-stream work on the device during the (microseconds-long)
// recording; the engine's CUDA work runs on the single inference worker.
// `WW_DECODE_GRAPH_STRICT=0` records on a non-blocking stream instead.
//
// The capture stream is created unregistered (plain cudaStreamCreate, not
// ds_create_stream): it never executes work, so the allocator's lifetime
// fences need not join it, no other thread records into it, and recording
// therefore does not hold the lifetime mutex while Rust host code runs (that
// lock is not reentrant: a tracked free on this thread would deadlock).
#include "env_flag.cuh"
#include "stream.cuh"
#include <cstdio>
#include <cstdlib>

extern "C" unsigned long long ds_dense_scratch_epoch();

namespace {
struct CaptureState {
    cudaStream_t stream[16] = {};
    // Unregistered non-blocking side streams that stand in for the
    // tensor-parallel transfer streams while recording (`ds_dg_side_stream`).
    cudaStream_t side[16] = {};
    int device = -1;
    int peer = -1;
};
thread_local CaptureState capture_state;
bool strict() {
    static const bool on = [] {
        const char *v = ds_getenv_flag("WW_DECODE_GRAPH_STRICT");
        return !v || v[0] != '0';
    }();
    return on;
}
// Errors a failed recording leaves behind; anything else is not ours to clear.
bool capture_error(cudaError_t e) {
    switch (e) {
    case cudaErrorStreamCaptureUnsupported:
    case cudaErrorStreamCaptureInvalidated:
    case cudaErrorStreamCaptureMerge:
    case cudaErrorStreamCaptureUnmatched:
    case cudaErrorStreamCaptureUnjoined:
    case cudaErrorStreamCaptureIsolation:
    case cudaErrorStreamCaptureImplicit:
    case cudaErrorStreamCaptureWrongThread:
    case cudaErrorCapturedEvent:
        return true;
    default:
        return false;
    }
}

// The recording stream and the side stream of `device` for this thread
// (created on first use, before any capture begins; the current device must
// be `device`).
cudaError_t capture_stream(int device, cudaStream_t *out) {
    cudaStream_t &stream = capture_state.stream[device];
    if (!stream) {
        auto rc = cudaStreamCreateWithFlags(&stream, strict() ? cudaStreamDefault : cudaStreamNonBlocking);
        if (rc != cudaSuccess) {
            stream = nullptr;
            return rc;
        }
    }
    cudaStream_t &side = capture_state.side[device];
    if (!side) {
        auto rc = cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking);
        if (rc != cudaSuccess) {
            side = nullptr;
            return rc;
        }
    }
    *out = stream;
    return cudaSuccess;
}
__global__ void inject_noop() {}
} // namespace

// Begin recording on `device` for this thread. On success every
// `ds_stream()` call on this thread for `device` returns the capture stream
// until ds_dg_capture_end. With `peer` >= 0 (`WW_DECODE_GRAPH=2`: segments
// with tensor-parallel projections), `ds_stream()` on the peer returns a
// second private stream of that device. It is not capturing by itself: it
// joins the recording through the projection's own event waits (fork) and
// must be joined back the same way (the projection's owner waits on the
// peer's done event), or the end of the capture fails with
// cudaErrorStreamCaptureUnjoined and the segment runs eagerly. Strict mode
// makes it a blocking stream too, so a peer-device launch that bypasses
// `ds_stream()` fails the recording.
extern "C" int ds_dg_capture_begin_peer(int device, int peer) {
    if (device < 0 || device >= 16 || capture_state.device >= 0 || peer >= 16 || peer == device)
        return int(cudaErrorInvalidValue);
    int current = -1;
    auto rc = cudaGetDevice(&current);
    if (rc != cudaSuccess) return int(rc);
    if (current != device) return int(cudaErrorInvalidDevice);
    cudaStream_t stream = nullptr, peer_stream = nullptr;
    if (peer >= 0) {
        rc = cudaSetDevice(peer);
        if (rc == cudaSuccess) rc = capture_stream(peer, &peer_stream);
        auto back = cudaSetDevice(device);
        if (rc == cudaSuccess) rc = back;
        if (rc != cudaSuccess) return int(rc);
    }
    rc = capture_stream(device, &stream);
    if (rc != cudaSuccess) return int(rc);
    rc = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (rc != cudaSuccess) return int(rc);
    ds_capture_streams[device] = stream;
    if (peer >= 0) ds_capture_streams[peer] = peer_stream;
    capture_state.device = device;
    capture_state.peer = peer;
    return 0;
}
extern "C" int ds_dg_capture_begin(int device) { return ds_dg_capture_begin_peer(device, -1); }

// End the recording started by ds_dg_capture_begin. Always restores the
// legacy stream. With `instantiate` set and a valid capture, *exec receives
// an executable graph; otherwise the recording is discarded and the first
// capture error (or the end-capture status) is returned.
extern "C" int ds_dg_capture_end(int instantiate, void **exec, size_t *nodes) {
    if (exec) *exec = nullptr;
    if (nodes) *nodes = 0;
    const int device = capture_state.device;
    if (device < 0) return int(cudaErrorInvalidValue);
    cudaStream_t stream = capture_state.stream[device];
    ds_capture_streams[device] = nullptr;
    if (capture_state.peer >= 0) ds_capture_streams[capture_state.peer] = nullptr;
    capture_state.device = -1;
    capture_state.peer = -1;
    cudaGraph_t graph = nullptr;
    auto rc = cudaStreamEndCapture(stream, &graph);
    // A capture-time failure (prohibited call, invalidated sequence) is not
    // sticky; clear only that kind so the eager fallback starts clean and an
    // unrelated pending error still reaches its owner.
    if (capture_error(cudaPeekAtLastError())) cudaGetLastError();
    if (rc == cudaSuccess && graph && nodes) cudaGraphGetNodes(graph, nullptr, nodes);
    if (rc == cudaSuccess && instantiate && graph) {
        cudaGraphExec_t instance = nullptr;
        rc = cudaGraphInstantiate(&instance, graph, 0);
        if (rc == cudaSuccess) *exec = instance;
    }
    if (graph) cudaGraphDestroy(graph);
    return int(rc);
}

// Whether this thread is recording (diagnostics and guards).
extern "C" int ds_dg_capturing() { return capture_state.device >= 0 ? 1 : 0; }

// While recording: this thread's side stream for the recording device or its
// peer (the tensor-parallel projection forks its copies onto these instead of
// the registered transfer streams). nullptr otherwise.
extern "C" cudaStream_t ds_dg_side_stream(int device) {
    if (capture_state.device < 0 || device < 0 || device >= 16) return nullptr;
    if (device != capture_state.device && device != capture_state.peer) return nullptr;
    return capture_state.side[device];
}

extern "C" int ds_tp_transfer_capturing();
// After a recording ended (successfully or not): 1 if any stream that could
// have joined it is still in capture mode (this thread's recording and side
// streams of `device` and `peer`, every tensor-parallel transfer stream).
// Eager work on such a stream would be captured or fail.
extern "C" int ds_dg_streams_capturing(int device, int peer) {
    int current = -1;
    cudaGetDevice(&current);
    int any = 0;
    for (int d : {device, peer}) {
        if (d < 0 || d >= 16) continue;
        cudaSetDevice(d);
        for (cudaStream_t s : {capture_state.stream[d], capture_state.side[d]}) {
            if (!s) continue;
            cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(s, &status) != cudaSuccess || status != cudaStreamCaptureStatusNone)
                any = 1;
        }
    }
    if (current >= 0) cudaSetDevice(current);
    return any || ds_tp_transfer_capturing();
}

// `WW_DECODE_GRAPH_INJECT_FAIL=1` (smoke test of the fallback): an empty
// kernel on the legacy stream of the current device. Inside a strict
// recording this fails with cudaErrorStreamCaptureImplicit and invalidates
// the capture; the segment then runs eagerly (`capture_failed`).
extern "C" int ds_dg_inject_legacy_noop() {
    inject_noop<<<1, 1, 0, cudaStreamLegacy>>>();
    return int(cudaGetLastError());
}

// Replay into the current device's legacy stream (`ds_stream()` outside a
// capture), behind every eager launch already queued there.
extern "C" int ds_dg_launch(void *exec) {
    if (!exec) return int(cudaErrorInvalidValue);
    return int(cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec), ds_stream()));
}

// Replay a graph that also has nodes on `peer` (tensor-parallel
// projections). The graph's peer nodes are ordered only after its own owner
// nodes, so fence it against eager work on both devices as one stream would
// be: the owner's legacy stream first waits for everything queued on the
// peer's legacy stream, and afterwards the peer's legacy stream waits for the
// replay (whose last node runs on the owner after joining every peer node).
extern "C" int ds_dg_launch_peer(void *exec, int peer) {
    if (!exec || peer < 0 || peer >= 16) return int(cudaErrorInvalidValue);
    static thread_local cudaEvent_t before[16] = {}, after[16] = {};
    int owner = -1;
    auto rc = cudaGetDevice(&owner);
    if (rc != cudaSuccess) return int(rc);
    if (owner < 0 || owner >= 16 || owner == peer) return int(cudaErrorInvalidDevice);
    if (!before[peer]) {
        rc = cudaSetDevice(peer);
        if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&before[peer], cudaEventDisableTiming);
        cudaSetDevice(owner);
        if (rc != cudaSuccess) { before[peer] = nullptr; return int(rc); }
    }
    if (!after[owner]) {
        rc = cudaEventCreateWithFlags(&after[owner], cudaEventDisableTiming);
        if (rc != cudaSuccess) { after[owner] = nullptr; return int(rc); }
    }
    rc = cudaSetDevice(peer);
    if (rc == cudaSuccess) rc = cudaEventRecord(before[peer], ds_stream());
    auto back = cudaSetDevice(owner);
    if (rc == cudaSuccess) rc = back;
    if (rc == cudaSuccess) rc = cudaStreamWaitEvent(ds_stream(), before[peer], 0);
    if (rc == cudaSuccess) rc = cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec), ds_stream());
    if (rc == cudaSuccess) rc = cudaEventRecord(after[owner], ds_stream());
    if (rc != cudaSuccess) return int(rc);
    rc = cudaSetDevice(peer);
    if (rc == cudaSuccess) rc = cudaStreamWaitEvent(ds_stream(), after[owner], 0);
    back = cudaSetDevice(owner);
    return int(rc == cudaSuccess ? back : rc);
}

extern "C" void ds_dg_destroy(int device, void *exec) {
    if (!exec) return;
    int old = -1;
    if (cudaGetDevice(&old) != cudaSuccess) return;
    if (device >= 0) cudaSetDevice(device);
    // A replay may still be queued; the executable must outlive it (a
    // multi-device replay is launched into this device's legacy stream and
    // its peer nodes finish before its last node there).
    cudaStreamSynchronize(nullptr);
    cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec));
    if (old >= 0) cudaSetDevice(old);
}

// Stream-ordered device copy / fill for the fixed graph inputs.
extern "C" int ds_dg_copy(void *dst, const void *src, size_t bytes) {
    if (!bytes) return 0;
    return int(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, ds_stream()));
}
extern "C" int ds_dg_zero(void *dst, size_t bytes) {
    if (!bytes) return 0;
    return int(cudaMemsetAsync(dst, 0, bytes, ds_stream()));
}

// Bumped whenever a dense projection context reallocates scratch: graphs that
// captured the old addresses must be recaptured.
extern "C" unsigned long long ds_dg_scratch_epoch() { return ds_dense_scratch_epoch(); }
