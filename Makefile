
NVCC = nvcc

INCLUDE = -Iinclude

NVCC_FLAGS = -std=c++17 -O2

BUILD = build

# Common CUDA implementations
QUANT_SRC = src/quantize.cu src/dequantize.cu
GEMM_SRC = src/gemm.cu
OUTPUT_SRC = src/output.cu

.PHONY: all clean run test-quant test-gemm test-output demo 

# Build everything
all: test-quant test-gemm test-output demo

# Create build directory
$(BUILD):
	mkdir -p $(BUILD)

# Quantization test
test-quant: $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDE) \
	tests/test_quantization.cu $(QUANT_SRC) \
	-o $(BUILD)/test_quantization

# GEMM test
test-gemm: $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDE) \
	tests/test_gemm.cu $(GEMM_SRC) \
	-o $(BUILD)/test_gemm

# Output conversion test
test-output: $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDE) \
	tests/test_output.cu $(OUTPUT_SRC) \
	-o $(BUILD)/test_output

# Complete application
demo: $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDE) \
	app/main.cu $(QUANT_SRC) $(GEMM_SRC) $(OUTPUT_SRC) \
	-o $(BUILD)/linear_demo

# Run individual tests
run-quant: test-quant
	./$(BUILD)/test_quantization

run-gemm: test-gemm
	./$(BUILD)/test_gemm

run-output: test-output
	./$(BUILD)/test_output

# Run complete application
run: demo
	./$(BUILD)/linear_demo

# Run all tests
test: test-quant test-gemm test-output
	./$(BUILD)/test_quantization
	./$(BUILD)/test_gemm
	./$(BUILD)/test_output

clean:
	rm -rf $(BUILD)
test-quant-device: $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDE) \
	tests/test_quantize_device.cu $(QUANT_SRC) \
	-o $(BUILD)/test_quant_device

run-quant-device: test-quant-device
	./$(BUILD)/test_quant_device

test-gemm-device:$(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDE) \
	tests/test_gemm_device.cu $(GEMM_SRC) \
	-o $(BUILD)/test_gemm_device

run-gemm-device: test-gemm-device
	./$(BUILD)/test_gemm_device

test-linear:
	$(NVCC) $(NVCC_FLAGS) $(INCLUDE) \
	tests/test_linear.cu \
	src/linear.cu \
	src/quantize.cu \
	src/gemm.cu \
	src/output.cu \
	-o build/test_linear

run-linear: test-linear
	./build/test_linear

test-benchmark: $(BUILD)
	$(NVCC) -arch=sm_86 -std=c++17 -O2 -Iinclude \
	benchmarks/benchmark_linear.cu \
	src/linear.cu \
	src/quantize.cu \
	src/gemm.cu \
	src/output.cu \
	-o build/benchmark_linear

run-benchmark: test-benchmark
	./build/benchmark_linear


test-benchmark-kernels: $(BUILD)
	$(NVCC) -arch=sm_86 -std=c++17 -O2 -Iinclude \
	benchmarks/benchmark_kernels.cu \
	src/linear.cu \
	src/quantize.cu \
	src/gemm.cu \
	src/output.cu \
	-o build/benchmark_kernels

run-benchmark-kernels: test-benchmark-kernels
	./build/benchmark_kernels

