
#include <iostream>
#include <cstdint>
#include <cmath>
#include <cuda_runtime.h>

#include "../include/quantization.cuh"

int main() {

    const int N = 8;

    // Original FP32 input
    float h_input[N] = {
        0.5f, 1.0f, 1.5f, 2.0f,
        -0.5f, -1.0f, -1.5f, -2.0f
    };

    int8_t h_quantized[N];
    float h_reconstructed[N];

    // Symmetric quantization scale
    float scale = 2.0f / 127.0f;

    // Step 1: Quantize
    quantize_cuda(
        h_input,
        h_quantized,
        scale,
        N
    );

    // Step 2: Dequantize
    dequantize_cuda(
        h_quantized,
        h_reconstructed,
        scale,
        N
    );

    // Step 3: Verify
    bool passed = true;

    std::cout << "Original | INT8 | Reconstructed | Error\n";
    std::cout << "----------------------------------------\n";

    for (int i = 0; i < N; i++) {

        float error = std::abs(
            h_input[i] - h_reconstructed[i]
        );

        std::cout
            << h_input[i] << " | "
            << static_cast<int>(h_quantized[i]) << " | "
            << h_reconstructed[i] << " | "
            << error << '\n';

        // Quantization error should be at most
        // approximately half a quantization step.
        if (error > scale * 0.51f) {
            passed = false;
        }
    }

    std::cout << "\n";

    if (passed) {
        std::cout << "TEST PASSED!\n";
    } else {
        std::cout << "TEST FAILED!\n";
    }

    return passed ? 0 : 1;
}
