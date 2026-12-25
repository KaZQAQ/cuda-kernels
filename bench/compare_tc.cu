// Compare forced paths or the public entry point against the original kernel.
// Only CUDA events around kernel launches contribute to the reported times.
#include "kernels.h"
#include "gemm_tc_variants.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Shape { int m, n, k; };
static constexpr Shape shapes[] = {
    {63,65,17}, {127,128,256}, {128,128,128}, {256,256,256}, {512,512,512}, {1024,1024,1024}, {1536,1536,1536},
    {2048,2048,2048}, {2560,2560,2560}, {3072,3072,3072}, {3584,3584,3584},
    {4096,4096,4096}, {512,4096,4096}, {1024,4096,4096}, {4096,1024,4096},
    {4096,4096,1024}, {2048,4096,2048}, {4096,2048,2048}, {1024,3072,768},
    {1537,2049,1025}, {3073,3076,3072}, {4095,4093,2047}, {513,3073,3073}, {1024,2304,4096}, {2048,4608,2048}
};

static const char* name(TcVariant v) {
    switch (v) {
    case TcVariant::Baseline: return "baseline";
    case TcVariant::Padded: return "pad";
    case TcVariant::Grouped: return "group";
    case TcVariant::GroupedPadded: return "both";
    }
    std::abort();
}

int main(int argc, char** argv) {
    const bool profile = argc == 2 && std::strcmp(argv[1], "--profile") == 0;
    const bool sweep = argc == 2 && std::strcmp(argv[1], "--sweep") == 0;
    if (argc != 1 && !profile && !sweep) return 2;

    constexpr size_t cap = 4096ull * 4096;
    float *a, *b, *c;
    for (auto p : {&a,&b,&c}) check(cudaMalloc(p, cap * sizeof(float)));
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1,1);
    std::vector<float> ref(cap), got(cap);
    for (auto p : {a,b}) {
        for (float& x : got) x = dist(rng);
        check(cudaMemcpy(p, got.data(), cap*sizeof(float), cudaMemcpyHostToDevice));
    }
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    if (!profile) std::puts("M,N,K,round,path,selected,ms");
    for (const Shape s : shapes) {
        const int m = s.m, n = s.n, k = s.k;
        const auto selected = select_gemm_tc(m,n,k);
        auto launch = [&](int id) {
            if (id == 4) gemm_tc(a,b,c,m,n,k);
            else gemm_tc_variant(a,b,c,m,n,k,static_cast<TcVariant>(id));
        };
        if (profile) {
            if (m == n && n == k && (m==1024 || m==2048 || m==3072 || m==4096)) {
                std::printf("%d: baseline then auto (%s)\n",m,name(selected));
                launch(0);
                launch(4);
                check(cudaDeviceSynchronize());
            }
            continue;
        }

        const int paths = sweep ? 4 : 2;
        auto path = [&](int j) { return sweep || j == 0 ? j : 4; };
        const size_t bytes = size_t(m)*n*sizeof(float);
        for (int j=0; j<paths; ++j) {
            check(cudaMemset(c, 0xff, bytes));
            launch(path(j));
            check(cudaGetLastError());
            check(cudaMemcpy(j ? got.data() : ref.data(), c, bytes, cudaMemcpyDeviceToHost));
            if (j && std::memcmp(got.data(), ref.data(), bytes) != 0) {
                std::fprintf(stderr,"Mismatch %dx%dx%d path %d\n",m,n,k,path(j));
                return 1;
            }
        }
        const long long work = 1LL*m*n*k;
        const int iters = work >= (1LL<<34) ? 2 : work >= (1LL<<31) ? 5 : 12;
        // Rotate the first path to reduce bias from dynamic clock changes.
        for (int r=-2; r<12; ++r) {
            for (int j=0; j<paths; ++j) {
                const int id = path((r+j+paths)%paths);
                check(cudaEventRecord(start));
                for (int i=0; i<iters; ++i) launch(id);
                check(cudaGetLastError());
                check(cudaEventRecord(end));
                check(cudaEventSynchronize(end));
                float ms;
                check(cudaEventElapsedTime(&ms,start,end));
                if (r>=0) std::printf("%d,%d,%d,%d,%s,%s,%.7f\n",m,n,k,r,
                    id==4 ? "auto" : name(static_cast<TcVariant>(id)),name(selected),ms/iters);
            }
        }
        std::fflush(stdout);
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    for (auto p : {a,b,c}) check(cudaFree(p));
}
