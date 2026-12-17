# cuda-kernels

从零手写的 CUDA 算子库：**elementwise → transpose → GEMM → FlashAttention**，
每一步都有正确性测试、可复现的 benchmark 和瓶颈分析（见 [docs/log.md](docs/log.md)，1000+ 行）。

## 亮点（RTX 4060 Laptop, sm_89）

| 算子 | 结果 |
|---|---|
| TF32 Tensor Core GEMM | 512–4096³ 达 **6.7–9.5 TFLOPS**，cuBLAS(TF32) 的 **0.63–0.95×** |
| FlashAttention（fp32, D=64） | 2048³ 约 **0.194 ms / 5.5 TFLOPS**（naive 5.7 ms，约 29×） |
| FlashAttention vs PyTorch SDPA(fp32) | 1024 起全面超过，2048/4096 领先 **1.21–1.67×** |
| 显存 | FlashAttention 不落盘 `S`，从 `O(Sq·Sk)` 降到 `O(Sq·D)` |

## 目录

```
include/     公共头：接口 kernels.h、计时 timing.h、TF32/PTX 工具 tc_utils.h
src/         kernel 实现
             add.cu      向量加（向量化 + 残差处理）
             transpose.cu 转置（naive / smem / padding）
             gemm.cu     FP32 GEMM（naive / smem / 寄存器分块 / cp.async）
             gemm_tc.cu  TF32 Tensor Core GEMM（mma.m16n8k8）
             attention.cu  attention（naive / FlashAttention 标量 + TC）
tests/       正确性测试（C++ CUDA + PyTorch）
bench/       benchmark / 参数扫描 / PyTorch 对比
bindings/    PyTorch C++ 绑定（attention_ext.cpp）
cuda_ops/    可 pip 安装的 Python 包
docs/log.md  优化日志（假设 → 改动 → 数据 → 结论，含失败尝试）
setup.py     PyTorch 扩展打包
Makefile     纯 CUDA 构建/测试/benchmark
```

## 环境

- GPU: RTX 4060 Laptop 8 GB（sm_89，24 SM）
- WSL2 Ubuntu 24.04，nvcc 12.0
- PyTorch 2.14.1+cu126，Python 3.12（venv 在 `~/venvs/torch`）

## 构建 & 运行（纯 CUDA）

```bash
make atest      # attention 正确性：13 形状（含 causal、D=4..64）
make abench     # attention 性能
make tctest     # TF32 Tensor Core GEMM 正确性
make tcbench    # TF32 Tensor Core GEMM 性能
make gbench     # FP32 GEMM 对比
make run        # 向量加
```

## PyTorch 扩展

```bash
python3 -m venv ~/venvs/torch
source ~/venvs/torch/bin/activate

# 国内镜像装 torch
pip install torch ninja --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu126/

# 可编辑安装（会编译 cuda_ops/_C*.so）
TORCH_DONT_CHECK_COMPILER_ABI=1 pip install -e . --no-build-isolation
```

```python
import torch
import cuda_ops

q = torch.randn(1, 8, 2048, 64, device="cuda")
k = torch.randn(1, 8, 2048, 64, device="cuda")
v = torch.randn(1, 8, 2048, 64, device="cuda")
o = cuda_ops.attention(q, k, v, causal=False)   # (B, H, Sq, D), float32
```

测试与 benchmark：

```bash
python tests/test_torch_attention.py     # 与 scaled_dot_product_attention 对拍
python bench/bench_torch_attention.py    # 延迟对比
```

> 本机 nvcc 12.0 比 torch 的 CUDA 12.6 旧一个小版本，所以安装时带
> `TORCH_DONT_CHECK_COMPILER_ABI=1`（只是跳过宿主编译器版本检查，不影响正确性）。
> 改完 `.cu` 后重建：`python setup.py build_ext --inplace`。

## 关键结果

**GEMM（TF32, 4096³）**：9.0 TFLOPS，cuBLAS 的 0.63×；DRAM 96% 饱和，受限于
64×64 分块的算术强度只有 16（平衡点 108）。

**FlashAttention**（D=64, fp32）：

| n | 单头（CUDA bench） | vs SDPA fp32（B=1,H=8） |
|---|---|---|
| 128 | 0.013 ms | — |
| 512 | 0.034 ms | 0.90×（causal 0.55×） |
| 1024 | 0.077 ms | **1.15×**（causal 0.86×） |
| 2048 | 0.194 ms | **1.63×**（causal 1.21×） |
| 4096 | — | **1.67×**（causal 1.34×） |

**关键发现**（详见 [docs/log.md](docs/log.md)）：

- 共享内存 padding：`+4` 而非 `+1`——`Qs[br+group][kk+tl]` 中要
  `(4*group+tl)%32` 才能铺满 32 个 bank；benchmark 0.805 → 0.241 ms
- FlashAttention 的三阶段：S 在共享内存、从不落显存；online softmax 用
  `alpha = exp(m_old - m_new)` 修正旧累积量
- cp.async 双缓冲 + `BR=32/BC=16` 把占用率从 11% 提到 21%
- 很多负结果也记录在日志里（256 线程变慢、BC=16 单独用变慢、padding 对 S 无收益等）

## 已知限制

- attention kernel 只支持 fp32、D ≤ 64（D=64 走 Tensor Core，其余走标量）
- Python 接口按 head 循环 launch，小序列（512）有 launch 开销
- 对比的 PyTorch SDPA fp32 path 不是 FlashAttention 后端（那需要 fp16/bf16）
