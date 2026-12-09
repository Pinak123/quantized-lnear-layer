
#include <iostream>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <algorithm>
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

int main()
{
    const int N = 512 * 512;

    float* h_input = new float[N];
    int8_t* h_output = new int8_t[N];

    // Deterministic input generation.
    srand(42);

    float max_abs = 0.0f;

    for (int i = 0; i < N; i++) {
        float value = ((rand() % 200001) - 100000) / 100000.0f;
        h_input[i] = value;
        max_abs = std::max(max_abs, std::abs(value));
    }

    // Explicitly use float scale, just like the CUDA kernel.
    float scale = max_abs / 127.0f;

    float* d_input = nullptr;
    int8_t* d_output = nullptr;

    CUDA_CHECK(cudaMalloc(&d_input, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, N * sizeof(int8_t)));

    CUDA_CHECK(cudaMemcpy(
        d_input, h_input, N * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    // Run CUDA quantization.
    CUDA_CHECK(quantize_cuda_device(
        d_input, d_output, scale, N
    ));

    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        h_output, d_output, N * sizeof(int8_t),
        cudaMemcpyDeviceToHost
    ));

    // CPU reference.
    int mismatches = 0;
    int max_error = 0;

    for (int i = 0; i < N; i++) {

        float scaled = h_input[i] / scale;

        // nearbyintf uses the current rounding mode,
        // normally round-to-nearest, ties-to-even.
        int expected = (int)nearbyintf(scaled);

        expected = std::max(-128, std::min(127, expected));

        int actual = static_cast<int>(h_output[i]);
        int error = std::abs(actual - expected);

        max_error = std::max(max_error, error);

        if (actual != expected) {
            mismatches++;

            if (mismatches <= 10) {
                std::cout
                    << "Mismatch at " << i
                    << " | Input: " << h_input[i]
                    << " | Scaled: " << scaled
                    << " | GPU: " << actual
                    << " | CPU: " << expected
                    << '\n';
            }
        }
    }

    std::cout << "\nQuantization test\n";
    std::cout << "Elements: " << N << '\n';
    std::cout << "Scale: " << scale << '\n';
    std::cout << "Mismatches: " << mismatches << '\n';
    std::cout << "Maximum integer error: " << max_error << '\n';

    std::cout << (mismatches == 0
        ? "RESULT: PASSED\n"
        : "RESULT: FAILED\n");

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));

    delete[] h_input;
    delete[] h_output;

    return mismatches == 0 ? 0 : 1;
}
