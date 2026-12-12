#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

__global__ void vecAdd(float *A, float *B, float *C, int N) {
    // 核心1：把 block 编号和 thread 编号压成一维全局索引，
    // 让每个 GPU 线程负责数组中的一个元素
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // 核心2：总线程数可能大于 N，必须做边界检查，防止最后多出的线程越界访存
    if (idx < N) {
        // 核心3：第 idx 个线程独立完成 C[idx] = A[idx] + B[idx]
        C[idx] = A[idx] + B[idx];
    }
}

int main() {
    int N = 1000000;

    // 每个 block 256 个线程，即 256 / 32 = 8 个 warp
    int threadsPerBlock = 256;

    // 核心4：向上取整，保证 blocksPerGrid * threadsPerBlock >= N
    // 这里 blocksPerGrid = (1000000 + 255) / 256 = 3907
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    // 核心5：启动 Grid = 3907 个 block，Block = 256 个线程
    // 总线程数 = 3907 * 256 = 1,000,192
    // 其中 1,000,000 个线程有效，多出的 192 个线程由 if (idx < N) 过滤
    vecAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);

    return 0;
}