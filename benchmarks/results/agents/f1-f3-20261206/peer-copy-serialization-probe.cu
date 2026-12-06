// Does a cudaMemcpyPeerAsync on a NON-BLOCKING owner stream wait for a host func holding the owner's legacy stream?
#include <cstdio>
#include <atomic>
#include <chrono>
#include <thread>
#include <cuda_runtime.h>
static std::atomic<int> started{0}, release{0};
static void CUDART_CB hold(void*) { started = 1; auto t = std::chrono::steady_clock::now();
  while (!release && std::chrono::steady_clock::now() - t < std::chrono::seconds(3)) std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
static double ms(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }
int main(int argc, char **argv) {
  int mode = atoi(argv[1]);  // 0 peer copy, 1 D2D same-device copy, 2 memset, 3 peer copy with owner->peer access enabled, 4 cudaMemcpyAsync default kind
  const int O = 0, P = 1; size_t n = 5120 * 4;
  float *src, *dst, *dloc;
  cudaSetDevice(P); cudaMalloc(&src, n); cudaMemset(src, 0x7f, n); cudaDeviceEnablePeerAccess(O, 0);
  cudaSetDevice(O); cudaMalloc(&dst, n); cudaMalloc(&dloc, n); cudaMemset(dst, 0, n); cudaMemset(dloc, 0x7f, n);
  if (mode == 3) cudaDeviceEnablePeerAccess(P, 0);
  cudaStream_t side; cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking);
  // warm the copy path once
  cudaMemcpyPeerAsync(dst, O, src, P, n, side); cudaStreamSynchronize(side); cudaMemset(dst, 0, n); cudaDeviceSynchronize();
  cudaLaunchHostFunc(0, hold, nullptr);
  while (!started) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  float *dst2; cudaMalloc(&dst2, n);
  if (mode >= 5) cudaMemcpyPeerAsync(dst2, O, src, P, n, 0);   // a legacy-stream peer copy queued behind the gate (layer A)
  if (mode == 8) cudaMemsetAsync(dst2, 0, n, 0);
  auto t = std::chrono::steady_clock::now();
  cudaError_t e;
  switch (mode) {
    case 0: case 3: e = cudaMemcpyPeerAsync(dst, O, src, P, n, side); break;
    case 1: e = cudaMemcpyAsync(dst, dloc, n, cudaMemcpyDeviceToDevice, side); break;
    case 2: e = cudaMemsetAsync(dst, 0x7f, n, side); break;
    case 4: e = cudaMemcpyAsync(dst, src, n, cudaMemcpyDefault, side); break;
    case 5: e = cudaMemcpyPeerAsync(dst, O, src, P, n, side); break;      // side peer copy after a queued legacy peer copy
    case 6: e = cudaMemcpyAsync(dst, dloc, n, cudaMemcpyDeviceToDevice, side); break;  // side D2D after it
    case 7: e = cudaMemsetAsync(dst, 0x7f, n, side); break;              // side memset after it
    default: e = cudaMemcpyPeerAsync(dst, O, src, P, n, side); break;
  }
  double issue = ms(t);
  cudaError_t s = cudaStreamSynchronize(side);
  double sync = ms(t);
  release = 1; cudaDeviceSynchronize();
  printf("mode %d: issue rc=%d %.3f ms, side sync rc=%d at %.3f ms -> %s\n", mode, e, issue, s, sync, sync > 2500 ? "SERIALIZED behind held legacy stream" : "independent");
}
