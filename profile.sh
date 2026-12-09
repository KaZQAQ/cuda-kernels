#!/usr/bin/env bash
# 用法：
#   ./profile.sh                                   # profile build/test_add 的第一个 kernel
#   ./profile.sh build/bench_transpose             # 指定可执行文件
#   ./profile.sh build/bench_transpose smem_kernel # 只 profile 名字匹配的 kernel
#   ./profile.sh build/bench_transpose pad_kernel 2  # 连采 2 个 launch
#
# 前置条件（一次性）：Windows 管理员 PowerShell 执行
#   reg add "HKLM\SYSTEM\CurrentControlSet\Services\nvlddmkm\Parameters" /v RmProfilingAdminOnly /t REG_DWORD /d 0 /f
# 然后重启。没有这一步会报 ERR_NVGPUCTRPERM。
set -euo pipefail

BIN=${1:-build/test_add}
KERNEL_FILTER=${2:-}
LAUNCH_COUNT=${3:-1}

if [[ ! -x "$BIN" ]]; then
    echo "找不到可执行文件: $BIN，先 make" >&2
    exit 1
fi

# 指标说明（名字要和本机 ncu 版本对得上）：
#   dram__throughput                     DRAM 吞吐占峰值百分比 -> 是否撞内存墙
#   sm__throughput                       SM 吞吐占峰值百分比   -> 是否撞计算墙
#   sm__warps_active                     warp 占用率（"achieved_occupancy" 的正式名字）
#   l1tex__data_bank_conflicts_..._shared 共享内存 bank conflict 次数
#
# 注意：ncu 2022.4 不认识 "achieved_occupancy" 这个别名，会报 Failed to find metric。
METRICS="dram__throughput.avg.pct_of_peak_sustained_elapsed"
METRICS="$METRICS,sm__throughput.avg.pct_of_peak_sustained_elapsed"
METRICS="$METRICS,sm__warps_active.avg.pct_of_peak_sustained_active"
METRICS="$METRICS,l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum"

ARGS=(
    --metrics "$METRICS"
    --launch-count "$LAUNCH_COUNT"
    --target-processes all
)

if [[ -n "$KERNEL_FILTER" ]]; then
    echo "只 profile 内核名匹配 regex:$KERNEL_FILTER 的 kernel（取前 $LAUNCH_COUNT 次 launch）"
    ARGS+=(-k "regex:$KERNEL_FILTER")
fi

ncu "${ARGS[@]}" "$BIN"
