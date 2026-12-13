#!/usr/bin/env bash
# GEMM 分块参数扫描。
# BM/BN/BK/TM/TN 是编译期常量，所以每换一组就要重新编译一次。
# 用法：./sweep.sh [n]     默认 n=1024
set -uo pipefail
cd "$(dirname "$0")" || exit 1

N=${1:-1024}

# BM  BN  BK  TM  TN
CONFIGS=(
  "64  64  16  4   4"
  "64  64  16  8   8"
  "64  64  32  4   4"
  "32  32  16  4   4"
  "128 128 8   8   8"
  "128 128 16  8   8"
  "128 64  16  8   4"
  "64  128 16  4   8"
)

printf "\n参数扫描 n=%d（FP32 峰值 13.82 TFLOPS）\n\n" "$N"
printf "%-20s %6s %6s %10s %8s %8s\n" "BM BN BK TM TN" "NT" "smem" "GFLOPS" "%cuBLAS" "verify"

for c in "${CONFIGS[@]}"; do
    read -r BM BN BK TM TN <<< "$c"

    # 用 sed 生成一份改了常量的临时源码，不动原文件
    sed -e "s/constexpr int BM *= *[0-9]*;/constexpr int BM = $BM;/" \
        -e "s/constexpr int BN *= *[0-9]*;/constexpr int BN = $BN;/" \
        -e "s/constexpr int BK *= *[0-9]*;/constexpr int BK = $BK;/" \
        -e "s/constexpr int TM *= *[0-9]*;/constexpr int TM = $TM;/" \
        -e "s/constexpr int TN *= *[0-9]*;/constexpr int TN = $TN;/" \
        -e "s/threadIdx\.y \* 16 + threadIdx\.x/threadIdx.y * (BN \/ TN) + threadIdx.x/" \
        src/gemm.cu > /tmp/gemm_cfg.cu

    NT=$(( (BM / TM) * (BN / TN) ))
    SMEM=$(( (BM * BK + BK * BN) * 4 ))

    if ! nvcc -O3 -std=c++17 -arch=sm_89 -Iinclude /tmp/gemm_cfg.cu bench/sweep_gemm.cu \
             -o /tmp/sweep_bin 2>/tmp/sweep_err; then
        printf "%-20s %6s %5sKB %10s %8s %8s\n" "$BM $BN $BK $TM $TN" "$NT" "$((SMEM/1024))" "COMPILE_FAIL" "-" "-"
        continue
    fi

    OUT=$(/tmp/sweep_bin "$N")
    GF=$(echo "$OUT" | awk '{print $1}')
    ST=$(echo "$OUT" | awk '{print $2}')

    # cuBLAS 在 1024³ 约 8069 GFLOPS，按比例给个参考列
    PCT=$(awk -v g="$GF" 'BEGIN{ if (g>0) printf "%.2f", g/8069.0; else printf "-" }')

    printf "%-20s %6s %5sKB %10s %8s %8s\n" "$BM $BN $BK $TM $TN" "$NT" "$((SMEM/1024))" "$GF" "$PCT" "$ST"
done

printf "\n"
