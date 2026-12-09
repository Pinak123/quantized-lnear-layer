
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "../include/linear.cuh"

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = (call);                             \
        if (err != cudaSuccess) {                             \
            fprintf(stderr, "CUDA error: %s\n",               \
                    cudaGetErrorString(err));                 \
            exit(EXIT_FAILURE);                               \
        }                                                     \
    } while (0)

int main() {
    const int M = 512;
    const int K = 512;
    const int N = 512;

    const int WARMUP = 20;
    const int ITERATIONS = 100;
    const int ROUNDS = 5;

    std::vector<float> h_input(M * K);
    std::vector<float> h_weights(K * N);
    std::vector<float> h_bias(N);

    // Generate reproducible, signed input values.
    std::mt19937 generator(42);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);

    for (float& value : h_input)
        value = distribution(generator);

    for (float& value : h_weights)
        value = distribution(generator);

    for (float& value : h_bias)
        value = distribution(generator);

    float *d_input, *d_weights, *d_bias, *d_output;

    CUDA_CHECK(cudaMalloc(&d_input, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_weights, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, M * N * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(
        d_input, h_input.data(),
        M * K * sizeof(float), cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_weights, h_weights.data(),
        K * N * sizeof(float), cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_bias, h_bias.data(),
        N * sizeof(float), cudaMemcpyHostToDevice
    ));

    float max_input = 0.0f;
    float max_weight = 0.0f;

    for (float value : h_input)
        max_input = std::max(max_input, std::abs(value));

    for (float value : h_weights)
        max_weight = std::max(max_weight, std::abs(value));

    const float input_scale = max_input / 127.0f;
    const float weight_scale = max_weight / 127.0f;

    auto run_linear = [&]() {
        cudaError_t err = quantized_linear_cuda_device(
            d_input,
            d_weights,
            d_bias,
            d_output,
            M, N, K,
            input_scale,
            weight_scale
        );

        if (err != cudaSuccess) {
            fprintf(stderr, "Linear error: %s\n",
                    cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }
    };

    // Warmup.
    for (int i = 0; i < WARMUP; i++)
        run_linear();

    CUDA_CHECK(cudaDeviceSynchronize());

    // Repeated end-to-end measurements.
    std::vector<double> latencies;

    for (int round = 0; round < ROUNDS; round++) {
        auto start = std::chrono::steady_clock::now();

        for (int i = 0; i < ITERATIONS; i++)
            run_linear();

        auto stop = std::chrono::steady_clock::now();

        double total_ms =
            std::chrono::duration<double, std::milli>(
                stop - start
            ).count();

        double average_ms = total_ms / ITERATIONS;
        latencies.push_back(average_ms);

        printf("Round %d: %.6f ms per call\n",
               round + 1, average_ms);
    }

    std::sort(latencies.begin(), latencies.end());

    double sum = 0.0;
    for (double latency : latencies)
        sum += latency;

    printf("\n===== Quantized Linear Benchmark =====\n");
    printf("Shape: M=%d, K=%d, N=%d\n", M, K, N);
    printf("Warmup iterations: %d\n", WARMUP);
    printf("Iterations per round: %d\n", ITERATIONS);
    printf("Rounds: %d\n", ROUNDS);
    printf("Mean latency: %.6f ms\n", sum / ROUNDS);
    printf("Median latency: %.6f ms\n",
           latencies[ROUNDS / 2]);
    printf("Minimum latency: %.6f ms\n", latencies.front());

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_weights));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_output));

    return 0;
}
