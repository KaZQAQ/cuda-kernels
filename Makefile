NVCC    ?= nvcc
ARCH    ?= -arch=sm_89
NVFLAGS := -O3 -std=c++17 $(ARCH) -lineinfo -Iinclude

# WSL 下有个坑：系统里同时装了 WSL 的驱动转发层 /usr/lib/wsl/lib/libcuda.so.1
# 和一个完整的 Linux 原生驱动 /usr/lib/x86_64-linux-gnu/libcuda.so.1（96MB，WSL 里不可用）。
# 一旦链接 libcublas，动态加载器会优先选中后者，直接报 "no CUDA-capable device is detected"。
# 所以凡是链接 cuBLAS 的程序，运行时必须把 wsl 目录放到最前面。
WSL_LIB := LD_LIBRARY_PATH=/usr/lib/wsl/lib

SRCS    := src/add.cu tests/test_add.cpp
BENCH_SRCS := src/add.cu bench/bench_add.cu
EDGE_SRCS  := src/add.cu tests/edge_test.cpp
TCHECK_SRCS := src/transpose.cu tests/test_transpose.cpp
TBENCH_SRCS := src/transpose.cu bench/bench_transpose.cu
GCHECK_SRCS := src/gemm.cu tests/test_gemm.cpp
GBENCH_SRCS := src/gemm.cu bench/bench_gemm.cu

HDRS    := include/kernels.h include/timing.h
TARGET  := build/test_add
BENCH   := build/bench_add
EDGE    := build/edge_test
TCHECK  := build/test_transpose
TBENCH  := build/bench_transpose
GCHECK  := build/test_gemm
GBENCH  := build/bench_gemm

.PHONY: all run bench edge tcheck tbench gemm gbench clean

all: $(TARGET) $(TCHECK) $(GCHECK)

$(TARGET): $(SRCS) $(HDRS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(SRCS) -o $@

$(BENCH): $(BENCH_SRCS) $(HDRS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(BENCH_SRCS) -o $@

$(EDGE): $(EDGE_SRCS) $(HDRS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(EDGE_SRCS) -o $@

$(TCHECK): $(TCHECK_SRCS) $(HDRS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(TCHECK_SRCS) -o $@

$(TBENCH): $(TBENCH_SRCS) $(HDRS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(TBENCH_SRCS) -o $@

$(GCHECK): $(GCHECK_SRCS) $(HDRS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(GCHECK_SRCS) -o $@

$(GBENCH): $(GBENCH_SRCS) $(HDRS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(GBENCH_SRCS) -o $@ -lcublas

run: $(TARGET)
	./$(TARGET)

bench: $(BENCH)
	./$(BENCH)

edge: $(EDGE)
	./$(EDGE)

tcheck: $(TCHECK)
	./$(TCHECK)

tbench: $(TBENCH)
	./$(TBENCH)

gemm: $(GCHECK)
	./$(GCHECK)

gbench: $(GBENCH)
	$(WSL_LIB) ./$(GBENCH)

clean:
	rm -rf build

# ---------------- D6：Tensor Core ----------------
TCCHECK_SRCS := src/gemm_tc.cu tests/test_tc.cpp
TCBENCH_SRCS := src/gemm.cu src/gemm_tc.cu bench/bench_tc.cu
TCCHECK := build/test_tc
TCBENCH := build/bench_tc

.PHONY: tctest tcbench

$(TCCHECK): $(TCCHECK_SRCS) $(HDRS) include/tc_utils.h include/gemm_tc_variants.h
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(TCCHECK_SRCS) -o $@

$(TCBENCH): $(TCBENCH_SRCS) $(HDRS) include/tc_utils.h include/gemm_tc_variants.h
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(TCBENCH_SRCS) -o $@ -lcublas

tctest: $(TCCHECK)
	./$(TCCHECK)

tcbench: $(TCBENCH)
	$(WSL_LIB) ./$(TCBENCH)

# ---------------- D7：Attention ----------------
ATCHECK_SRCS := src/attention.cu tests/test_attention.cpp
ATBENCH_SRCS := src/attention.cu bench/bench_attention.cu
ATCHECK := build/test_attention
ATBENCH := build/bench_attention

.PHONY: atest abench

$(ATCHECK): $(ATCHECK_SRCS) $(HDRS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(ATCHECK_SRCS) -o $@

$(ATBENCH): $(ATBENCH_SRCS) $(HDRS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(ATBENCH_SRCS) -o $@

atest: $(ATCHECK)
	./$(ATCHECK)

abench: $(ATBENCH)
	./$(ATBENCH)

.PHONY: tccompare tcprofile

build/compare_tc: src/gemm_tc.cu bench/compare_tc.cu include/kernels.h include/tc_utils.h include/gemm_tc_variants.h
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/gemm_tc.cu bench/compare_tc.cu -o $@

tccompare: build/compare_tc
	./build/compare_tc

tcprofile: build/compare_tc
	ncu --set full -k regex:gemm_tc_kernel -o build/tc-dispatch -f ./build/compare_tc --profile
