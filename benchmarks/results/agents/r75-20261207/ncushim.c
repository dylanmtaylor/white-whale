// r75 ncu window shim: --profile-from-start off; profiling is switched on while /prefix/ncu.on exists.
#include <cuda.h>
#include <cudaProfiler.h>
#include <pthread.h>
#include <stdio.h>
#include <unistd.h>
static void toggle(int on) {
    int n = 0;
    cuInit(0);
    cuDeviceGetCount(&n);
    for (int d = 0; d < n; d++) {
        CUdevice dev; CUcontext c;
        if (cuDeviceGet(&dev, d) || cuDevicePrimaryCtxRetain(&c, dev)) continue;
        cuCtxSetCurrent(c);
        CUresult r = on ? cuProfilerStart() : cuProfilerStop();
        fprintf(stderr, "ncushim device %d profiler %s rc=%d\n", d, on ? "start" : "stop", (int)r);
        cuCtxSetCurrent(NULL);
        cuDevicePrimaryCtxRelease(dev);
    }
}
static void *watch(void *a) {
    (void)a; int on = 0;
    for (;;) {
        int want = access("/prefix/ncu.on", F_OK) == 0;
        if (want != on) { toggle(want); on = want; }
        usleep(100000);
    }
    return 0;
}
__attribute__((constructor)) static void ncushim_init(void) {
    pthread_t t; pthread_create(&t, 0, watch, 0); pthread_detach(t);
}
