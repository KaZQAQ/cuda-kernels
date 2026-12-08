// 占用率探针：不需要 ncu 就能算出"每种 block 大小下，每个 SM 能驻留多少线程"。
// 用它验证一个常见假设：block 变大会不会因为寄存器压力把 occupancy 打下来。
//
// 编译：nvcc -O3 -arch=sm_89 -Iinclude src/add.cu bench/occupancy_probe.cu -o build/occ
// 运行：./build/occ

#include <cstdio>
#include <cuda_runtime.h>

// 声明 add.cu 里的 kernel（同一个 __global__ 只能有一个定义，这里只是引用）
__global__ void add_kernel(const float*, const float*, float*, int);
__global__ void add_kernel_float4(const float4*, const float4*, float4*, int);
__global__ void add_kernel_float4_gs(const float4*, const float4*, float4*, int);

struct K {
    const char* name;
    const void* fn;
};

int main() {
    int dev = 0;
    cudaGetDevice(&dev);

    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, dev);

    int max_threads_p_sm = 0, regs_p_sm = 0, smem_p_sm = 0, max_blocks_p_sm = 0;
    cudaDeviceGetAttribute(&max_threads_p_sm, cudaDevAttrMaxThreadsPerMultiProcessor, dev);
    cudaDeviceGetAttribute(&regs_p_sm, cudaDevAttrMaxRegistersPerMultiprocessor, dev);
    cudaDeviceGetAttribute(&smem_p_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
    cudaDeviceGetAttribute(&max_blocks_p_sm, cudaDevAttrMaxBlocksPerMultiprocessor, dev);

    printf("# 设备限制\n\n");
    printf("| 项 | 值 |\n|---|---|\n");
    printf("| SM 数量 | %d |\n", p.multiProcessorCount);
    printf("| 每 SM 最大线程 | %d |\n", max_threads_p_sm);
    printf("| 每 SM 最大 block | %d |\n", max_blocks_p_sm);
    printf("| 每 SM 寄存器 | %d (32-bit) |\n", regs_p_sm);
    printf("| 每 SM 共享内存 | %d B |\n", smem_p_sm);
    printf("| L2 缓存 | %d B (%.0f MB) |\n", p.l2CacheSize, p.l2CacheSize / 1048576.0);
    printf("| 显存位宽 | %d bit |\n", p.memoryBusWidth);
    printf("| 显存时钟 | %.0f MHz |\n", p.memoryClockRate / 1000.0);
    printf("| 理论带宽 | %.1f GB/s |\n",
           2.0 * p.memoryClockRate * 1000.0 * (p.memoryBusWidth / 8) / 1e9);

    K ks[] = {
        {"add_kernel",          (const void*)add_kernel},
        {"add_kernel_float4",   (const void*)add_kernel_float4},
        {"add_kernel_float4_gs",(const void*)add_kernel_float4_gs},
    };
    int blocks[] = {128, 256, 512, 1024};

    printf("\n# 占用率（理论值）\n\n");
    printf("| kernel | block | 寄存器/线程 | blocks/SM | 线程/SM | occupancy |\n");
    printf("|---|---|---|---|---|---|\n");

    for (auto& k : ks) {
        cudaFuncAttributes a{};
        cudaFuncGetAttributes(&a, k.fn);
        for (int b : blocks) {
            int bps = 0;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, k.fn, b, 0);
            int threads = bps * b;
            printf("| %s | %d | %d | %d | %d | %.1f%% |\n",
                   k.name, b, a.numRegs, bps, threads,
                   100.0 * threads / max_threads_p_sm);
        }
    }
    printf("\n");
    return 0;
}
