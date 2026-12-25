# cuda-kernels

从零手写的 CUDA 算子库：**elementwise → transpose → GEMM → FlashAttention**，
并通过 PyTorch 扩展接进 GPT-2；每一步都有正确性测试、可复现的 benchmark 和瓶颈分析
（见 [docs/log.md](docs/log.md)，约 1200 行，含失败尝试）。

## 亮点（RTX 4060 Laptop, sm_89）

| 结果 | 数字 |
|---|---|
| TF32 Tensor Core GEMM | 4096³ 对原版 **1.393×**，36/36 轮更快，详见[计时与硬件计数器](docs/tf32/) |
| FlashAttention（fp32, D=64, 单头） | 2048² 约 **0.171 ms / 6.3 TFLOPS**（naive 5.3 ms，约 31×） |
| FlashAttention vs PyTorch SDPA(fp32) | B=1,H=8 时 512–4096 领先 **1.88–2.07×** |
| GPT-2 端到端 | 替换 SDPA 后 **1.03–1.08×**；attention 占比 6–15% |
| 显存 | FlashAttention 不落盘 `S`：O(Sq·Sk) → O(Sq·D) |

## 目录

```
include/     公共头：接口 kernels.h、计时 timing.h、TF32/PTX 工具 tc_utils.h
src/         kernel 实现
             add.cu       向量加（向量化 + 残差处理）
             transpose.cu 转置（naive / smem / padding）
             gemm.cu      FP32 GEMM（naive / smem / 寄存器分块 / cp.async）
             gemm_tc.cu   TF32 Tensor Core GEMM（mma.m16n8k8）
             attention.cu attention（naive / FlashAttention 标量 + TC）
tests/       正确性测试（C++ CUDA + PyTorch）
bench/       benchmark / 参数扫描 / PyTorch 对比
bindings/    PyTorch C++ 绑定（attention_ext.cpp）
cuda_ops/    可 pip 安装的 Python 包
scratch/     GPT-2 集成脚本（probe / e2e / attention share）
docs/log.md  优化日志（假设 → 改动 → 数据 → 结论，含失败尝试）
setup.py     PyTorch 扩展打包
Makefile     纯 CUDA 构建/测试/benchmark
```

## 环境

- GPU: RTX 4060 Laptop 8 GB（sm_89，24 SM）
- WSL2 Ubuntu 24.04，nvcc 12.0
- Python 3.12 venv：**torch 2.14.1+cu126** + transformers 5.27.1

> 驱动 620.85 之后，torch 初始化 CUDA 需要把 WSL 的驱动目录加进 `LD_LIBRARY_PATH`
> （否则 old `libnvidia-ptxjitcompiler` 与新的 `libcuda` 混用会段错误）：
>
> ```bash
> export LD_LIBRARY_PATH=$(dirname $(find /usr/lib/wsl/drivers -name libnvidia-ptxjitcompiler.so.1 | head -1)):$LD_LIBRARY_PATH
> ```

## 构建 & 运行（纯 CUDA）

```bash
make atest      # attention 正确性：13 形状（含 causal、D=4..64）
make abench     # attention 性能（naive vs FlashAttention）
make tctest     # TF32 Tensor Core GEMM 正确性
make tcbench    # TF32 Tensor Core GEMM 与 cuBLAS 对比
make tccompare  # 25 种形状下比较原版及自动路径
make tcprofile  # 需要 ncu 和硬件计数器访问权限
make gbench     # FP32 GEMM 对比
make run        # 向量加
```

## PyTorch 扩展

```bash
python3 -m venv ~/venvs/dev
source ~/venvs/dev/bin/activate

pip install torch==2.14.1 --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu126/
pip install ninja transformers

# 驱动 620.85+ 需要（见上）；建议写进 ~/.bashrc
export LD_LIBRARY_PATH=$(dirname $(find /usr/lib/wsl/drivers -name libnvidia-ptxjitcompiler.so.1 | head -1)):$LD_LIBRARY_PATH

# 可编辑安装（编译 cuda_ops/_C*.so）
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
python bench/bench_torch_attention.py    # 延迟对比 vs SDPA fp32

python scratch/gpt2_e2e.py               # 把 SDPA 替换成 cuda_ops，比较 GPT-2 端到端
python scratch/gpt2_attn_share.py        # attention 在 GPT-2 里占多少时间
```

> 本机 nvcc 12.0 比 torch 的 CUDA 12.6 旧一个小版本，安装时带
> `TORCH_DONT_CHECK_COMPILER_ABI=1`（只跳过宿主编译器版本检查）。
> 改完 `.cu` 后重建：`python setup.py build_ext --inplace`。

## 关键结果

### TF32 GEMM 自动调度

原有 `gemm_tc(A, B, C, M, N, K)` 接口不变。输入是连续行主序 FP32 矩阵，TF32 乘法、FP32 累加。M 或 N 为零时跳过计算，K 为零时输出全零。使用同一个 64×64×16 分块模板，编译出四个版本，主机端按形状静态选择，无在线试跑和设备同步。

| 条件（按顺序判断） | 路径 | 设计依据 |
|---|---|---|
| M < 128 或 N < 128 或 K < 64 | baseline | 保留小尺寸原版 |
| M ≥ 512 且 K ≥ 3072 且 N×K ≥ 3072² | both | 每 8 个行块一组，提高 B 的 L2 复用，同时使用 padding |
| 其他 | pad | 双缓冲 As/Bs 行跨度从 16/64 调到 20/72，降低 bank conflict |

最后一组按实际行块数映射。非对齐 K 或 N 保留原有标量边界路径。仅分组的 group 版本用于消融实验。阈值根据本机扫描确定，换 GPU 后建议重跑 `--sweep`。可通过 `include/gemm_tc_variants.h` 查询策略或强制指定版本。

| M×N×K | 原版 ms | 自动调度 ms | 配对加速比 | 更快轮数 |
|---|---:|---:|---:|---:|
| 1024³ | 0.248 | 0.230 | 1.135× | 27/36 |
| 2048³ | 1.770 | 1.557 | 1.154× | 28/36 |
| 3072³ | 8.875 | 6.002 | 1.298× | 28/36 |
| 4096³ | 20.897 | 14.864 | 1.393× | 36/36 |
| 512×4096×4096 | 2.085 | 1.557 | 1.345× | 29/36 |

以上为相对原始 TF32 内核的配对结果。耗时和配对比各自取中位数。Nsight Compute 在 4096³ 上测得 DRAM 读取从 4.428 GB 降到 0.703 GB，L2 命中从 49.74% 提升到 93.58%。[全部 25 种形状、回放指标和复现步骤](docs/tf32/)。

`make tctest` 对 20 种形状分别检查四条显式路径和自动路径，对照 CPU double 累加、基线输出及输出缓冲区两侧的哨兵。另测空输入和调度边界。大矩阵在 `tccompare` 中对照完整基线输出。

**FlashAttention 单头**（`make abench`，5 次中位数）：

| Sq=Sk | naive (ms) | flash (ms) | flash GF/s |
|---|---|---|---|
| 128 | 0.024 | 0.011 | 382 |
| 256 | 0.063 | 0.017 | 1010 |
| 512 | 0.218 | 0.030 | 2260 |
| 1024 | 1.222 | 0.068 | 3963 |
| 2048 | 5.303 | **0.171** | **6279** |

**vs PyTorch SDPA fp32**（B=1, H=8, D=64，5 次中位数）：

| n | causal | SDPA (ms) | ours (ms) | speedup |
|---|---|---|---|---|
| 512 | False | 0.294 | 0.157 | **1.93×** |
| 512 | True | 0.196 | 0.095 | **1.89×** |
| 1024 | False | 0.981 | 0.470 | **2.07×** |
| 1024 | True | 0.601 | 0.290 | **2.07×** |
| 2048 | False | 3.501 | 1.859 | **1.88×** |
| 2048 | True | 2.004 | 1.025 | **1.96×** |
| 4096 | False | 13.853 | 7.229 | **1.93×** |
| 4096 | True | 7.325 | 3.731 | **1.94×** |

**GPT-2 端到端**（fp32，固定输入，5 次中位数）：

| seq | SDPA (ms) | ours (ms) | speedup | attention 占比 (SDPA / ours) |
|---|---|---|---|---|
| 128 | 9.167 | 8.783 | **1.03×** | 8.2% / 7.4% |
| 512 | 32.729 | 30.806 | **1.04×** | 10.3% / 6.2% |
| 1024 | 66.088 | 60.923 | **1.08×** | 15.5% / 8.9% |

> speedup 为 5 次运行内 base/ours 比值的中位数；时间两列是各自的中位数。

**关键发现**（详见 [docs/log.md](docs/log.md)）：

- 共享内存 padding：`+4` 而非 `+1`——`Qs[br+group][kk+tl]` 中要
  `(4*group+tl)%32` 才能铺满 32 个 bank；benchmark 0.805 → 0.241 ms
- FlashAttention 三阶段：S 在共享内存、从不落显存；online softmax 用
  `alpha = exp(m_old - m_new)` 修正旧累积量
- cp.async 双缓冲 + `BR=32/BC=16` 把占用率从 11% 提到 21%
- 把 head 循环塞进 kernel 的 `grid.y`（一次 launch 处理 B×H）后，GPT-2 的 attention
  时间降 1.8~2.8×，小尺寸（512）相对 SDPA 从 0.90× 变为 1.93×
- 端到端只有 1.03~1.08×：attention 在 GPT-2 里只占 6~15%（这就是为什么不能只看单算子）
- 很多负结果也记录在日志里（256 线程变慢、BC=16 单独用变慢、padding 对 S 无收益等）

## 已知限制

- attention kernel 只支持 fp32、D ≤ 64（D=64 走 Tensor Core，其余走标量）
- 不支持 GQA（Q/K 头数必须相同）；Qwen 系列需要再改
- 对比的 PyTorch SDPA fp32 path 不是 FlashAttention 后端（那需要 fp16/bf16）
- GPT-2 端到端只测了 prefill（整段 forward），没有覆盖 decode / KV cache
