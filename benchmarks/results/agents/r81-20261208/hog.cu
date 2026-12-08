// r81: VRAM hog for the forced-pressure reproduction. Allocates (free - keep_mib) on the only visible device, prints the
// sizes, then holds the memory until the file <stop> exists. usage: hog <keep_mib> <stop-file>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    size_t keep = (size_t)atol(argv[1]) << 20;
    cudaSetDevice(0);
    size_t f = 0, t = 0; cudaMemGetInfo(&f, &t);
    size_t want = f > keep ? f - keep : 0, got = 0; void* p = nullptr;
    // allocate in 256 MiB pieces, then smaller, so fragmentation does not stop us early
    for (size_t step = 256ull << 20; step >= (2ull << 20); step /= 2)
        while (got + step <= want && cudaMalloc(&p, step) == cudaSuccess) got += step;
    cudaMemGetInfo(&f, &t);
    printf("hog: allocated %zu MiB, free now %zu MiB\n", got >> 20, f >> 20); fflush(stdout);
    while (access(argv[2], F_OK) != 0) usleep(20000);
    printf("hog: released\n");
    return 0;
}
