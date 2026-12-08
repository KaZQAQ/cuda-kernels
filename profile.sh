#!/usr/bin/env bash
# 用法：
#   ./profile.sh                    # 默认 profile build/test_add
#   ./profile.sh build/test_add
#
# 前置条件（一次性）：Windows 侧以管理员身份执行
#   reg add "HKLM\SYSTEM\CurrentControlSet\Services\nvlddmkm\Parameters" /v RmProfilingAdminOnly /t REG_DWORD /d 0 /f
# 然后重启。没有这一步会报 ERR_NVGPUCTRPERM。
set -euo pipefail

BIN=${1:-build/test_add}

if [[ ! -x "$BIN" ]]; then
    echo "找不到可执行文件: $BIN，先 make" >&2
    exit 1
fi

# 这几个指标是 D3/D6 要看的核心：
#   dram__throughput   -> 是否撞内存墙
#   sm__throughput     -> 是否撞计算墙
#   achieved_occupancy -> 实际占用率（不是理论值）
#   bank_conflicts     -> shared memory 冲突次数
ncu \
    --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__throughput.avg.pct_of_peak_sustained_elapsed,\
achieved_occupancy,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum \
    --target-processes all \
    --print-summary per-kernel \
    "$BIN"
