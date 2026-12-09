NVCC    ?= nvcc
ARCH    ?= -arch=sm_89
NVFLAGS := -O3 -std=c++17 $(ARCH) -lineinfo -Iinclude

SRCS    := src/add.cu tests/test_add.cpp
BENCH_SRCS := src/add.cu bench/bench_add.cu
EDGE_SRCS  := src/add.cu tests/edge_test.cpp
TCHECK_SRCS := src/transpose.cu tests/test_transpose.cpp
TBENCH_SRCS := src/transpose.cu bench/bench_transpose.cu

HDRS    := include/kernels.h include/timing.h
TARGET  := build/test_add
BENCH   := build/bench_add
EDGE    := build/edge_test
TCHECK  := build/test_transpose
TBENCH  := build/bench_transpose

.PHONY: all run bench edge tcheck tbench clean

all: $(TARGET) $(TCHECK)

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

clean:
	rm -rf build
