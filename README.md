# cuda-kernels

从一次 matmul 出发，逐级优化的 CUDA 算子实现。目标：每个版本都有
**正确性测试 + 可复现的性能数字 + 瓶颈分析**。

## 环境

- GPU: RTX 4060 Laptop (sm_89, 8 GB, 理论带宽 272 GB/s)
- **主力：WSL2 / Ubuntu 24.04，CUDA 12.0，nvcc + make**
- 备选：Windows，CUDA 12.8 + MSVC 2022 BuildTools
- Profiling: Nsight Compute 2025.1（Windows 侧）/ ncu 2022.4（WSL 侧）

## 构建与运行（WSL，主力）

```bash
cd /mnt/c/Users/24505/Documents/deepseek-harness/default-workspace/cuda-kernels
make          # 编译
make run      # 编译并运行
make clean
```

## 构建与运行（Windows，备选）

```powershell
.\build.ps1
.\build\test_add.exe
```

## Profiling

```bash
./profile.sh          # 需要先做一次 Windows 管理员注册表设置，见脚本头部注释
```

## 目录

```
include/     头文件（kernels.h 接口，timing.h 计时工具）
src/         kernel 实现
tests/       正确性对拍 + 性能测量
docs/        优化日志（假设 → 改动 → 结果）
bench/       参数扫描脚本（D9 之后）
```

## 进度

| 版本 | 内容 | 正确性 | 带宽/GFLOPS | 峰值占比 |
|---|---|---|---|---|
| v1 | naive add | | | |
