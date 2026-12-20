#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include "kernels.h"

torch::Tensor attention_forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "q/k/v must be CUDA tensors");
    TORCH_CHECK(q.scalar_type() == torch::kFloat32 &&
                k.scalar_type() == torch::kFloat32 &&
                v.scalar_type() == torch::kFloat32, "q/k/v must be float32");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "q/k/v must be 4D (B,H,S,D)");

    auto qc = q.contiguous();
    auto kc = k.contiguous();
    auto vc = v.contiguous();

    const int64_t B = qc.size(0), H = qc.size(1);
    const int64_t Sq = qc.size(2), D = qc.size(3);
    const int64_t Sk = kc.size(2);

    TORCH_CHECK(kc.size(0) == B && kc.size(1) == H && kc.size(3) == D, "k shape mismatch");
    TORCH_CHECK(vc.size(0) == B && vc.size(1) == H && vc.size(2) == Sk && vc.size(3) == D, "v shape mismatch");
    TORCH_CHECK(D <= 64, "kernel supports D <= 64");

    c10::cuda::CUDAGuard guard(qc.device());

    auto out = torch::empty_like(qc);

    attention_flash_batched(qc.data_ptr<float>(), kc.data_ptr<float>(), vc.data_ptr<float>(),
                            out.data_ptr<float>(), (int)B, (int)H,
                            (int)Sq, (int)Sk, (int)D, causal);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("attention", &attention_forward, "FlashAttention forward (float32, B,H,S,D)");
}