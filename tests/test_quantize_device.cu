
#include <iostream>
#include <cstdint>
#include <cmath>
#include <cuda_runtime.h>

#include "../include/quantization.cuh"

#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t err = call;                                   \
    if (err != cudaSuccess) {                                 \
        std::cerr << "CUDA Error: "                            \
                  << cudaGetErrorString(err) << '\n';          \
        return 1;                                             \
    }                                                         \
} while (0)

int main() {

    const int N = 8;

    float h_input[N] = {
        0.5f, 1.0f, 1.5f, 2.0f,
        -0.5f, -1.0f, -1.5f, -2.0f
    };

    int8_t h_output[N];

    float scale = 2.0f / 127.0f;

    // GPU pointers
    float* d_input;
    int8_t* d_output;

    // 1. Allocate GPU memory
    CUDA_CHECK(cudaMalloc(
        &d_input, N * sizeof(float)
    ));

    CUDA_CHECK(cudaMalloc(
        &d_output, N * sizeof(int8_t)
    ));

    // 2. Copy input to GPU
    CUDA_CHECK(cudaMemcpy(
        d_input,
        h_input,
        N * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    // 3. Call device-facing function
    quantize_cuda_device(
        d_input,
        d_output,
        scale,
        N
    );

    // 4. Check kernel execution
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // 5. Copy output back to CPU
    CUDA_CHECK(cudaMemcpy(
        h_output,
        d_output,
        N * sizeof(int8_t),
        cudaMemcpyDeviceToHost
    ));

    // 6. Verify output
    int8_t expected[N] = {
        32, 64, 95, 127,
        -32, -64, -95, -127
    };

    bool passed = true;

    std::cout << "Input | GPU INT8 | Expected\n";
    std::cout << "----------------------------\n";

    for (int i = 0; i < N; i++) {

        std::cout
            << h_input[i] << " | "
            << static_cast<int>(h_output[i]) << " | "
            << static_cast<int>(expected[i])
            << '\n';

        if (h_output[i] != expected[i]) {
            passed = false;
        }
    }

    std::cout << '\n';

    std::cout << (passed
        ? "DEVICE QUANTIZATION TEST PASSED!\n"
        : "DEVICE QUANTIZATION TEST FAILED!\n");

    // 7. Free GPU memory
    cudaFree(d_input);
    cudaFree(d_output);

    return passed ? 0 : 1;
}
