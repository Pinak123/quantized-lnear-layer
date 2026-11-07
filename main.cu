#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>

#include "include/quantization.cuh"

int main(int argc, char* argv[]) {
    int N=1000;
    float scale = 1.0f;
    if (argc > 1) {
        N = std::stoi(argv[1]);
    }
    std::vector<float> input(N);
    std::vector<int8_t> quantized(N);
    std::vector<float> dequantized(N);

    float max_abs = 0.0f;
    // Generate some random input data
    for (int i = 0; i < N; ++i) {
        input[i] = static_cast<float>(rand()) / RAND_MAX * 255.0f - 128.0f; // Random float in range [-128, 127]
        max_abs = std::max(max_abs, std::abs(input[i]));
    }
    // Calculate scale based on the maximum absolute value - Symmetric quantization Scale
    scale = max_abs / 127.0f;
    // Quantize the input data
    quantize_cuda(input.data(), quantized.data(), scale, N);
    // Dequantize the quantized data
    dequantize_cuda(quantized.data(), dequantized.data(), scale, N);
    // calculate the mean squared error between the original and dequantized data
    float mse = 0.0f;
    for (int i = 0; i < N; ++i) {
        mse += (input[i] - dequantized[i]) * (input[i] - dequantized[i]);
    }
    mse /= N;
    std::cout << "Mean Squared Error: " << mse << std::endl;    
    std::cout << "Scale used for quantization: " << scale << std::endl;
    std::cout << "First 10 original values: ";
    for (int i = 0; i < 10; ++i) {
        std::cout << input[i] << " ";
    }
    std::cout << std::endl;
    std::cout << "First 10 quantized values: ";
    for (int i = 0; i < 10; ++i) {
        std::cout << static_cast<int>(quantized[i]) << " ";
    }
    std::cout << std::endl;
    std::cout << "First 10 dequantized values: ";
    for (int i = 0; i < 10; ++i) {
        std::cout << dequantized[i] << " ";
    }
    std::cout << std::endl; 
    
    return 0;
}