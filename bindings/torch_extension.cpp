
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <climits>
#include "../include/linear.cuh"

torch::Tensor quantized_linear(
    torch::Tensor input,
    torch::Tensor weights,
    torch::Tensor bias,
    double input_scale,
    double weight_scale
) {
    // 1. Validate tensor devices
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(weights.is_cuda(), "Weights must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");

    TORCH_CHECK(
        input.device() == weights.device() &&
        input.device() == bias.device(),
        "All tensors must be on the same CUDA device"
    );

    // 2. Validate dimensions
    TORCH_CHECK(input.dim() == 2, "Input must have shape [M, K]");
    TORCH_CHECK(weights.dim() == 2, "Weights must have shape [N, K]");
    TORCH_CHECK(bias.dim() == 1, "Bias must have shape [N]");

    // 3. Validate data types
    TORCH_CHECK(input.scalar_type() == torch::kFloat32,
                "Input must be float32");
    TORCH_CHECK(weights.scalar_type() == torch::kFloat32,
                "Weights must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32,
                "Bias must be float32");

    const int64_t M = input.size(0);
    const int64_t K = input.size(1);
    const int64_t N = weights.size(0);

    TORCH_CHECK(weights.size(1) == K,
                "Input and weight dimensions do not match");
    TORCH_CHECK(bias.size(0) == N,
                "Bias dimension does not match output features");

    TORCH_CHECK(M > 0 && N > 0 && K > 0,
                "Tensor dimensions must be positive");

    // Our current CUDA API uses int dimensions.
    TORCH_CHECK(
        M <= INT_MAX && N <= INT_MAX && K <= INT_MAX,
        "Tensor dimensions exceed supported int range"
    );

    // 4. Set the current CUDA device
    c10::cuda::CUDAGuard device_guard(input.device());

    // 5. Make tensors contiguous
    auto input_c = input.contiguous();
    auto bias_c = bias.contiguous();

    // PyTorch Linear weights: [N, K]
    // Our GEMM B matrix:      [K, N]
    auto weights_kn = weights.transpose(0, 1).contiguous();

    // 6. Allocate output: [M, N]
    auto output = torch::empty(
        {M, N},
        input.options()
    );

    // 7. Call existing CUDA implementation
    cudaError_t err = quantized_linear_cuda_device(
        input_c.data_ptr<float>(),
        weights_kn.data_ptr<float>(),
        bias_c.data_ptr<float>(),
        output.data_ptr<float>(),
        static_cast<int>(M),
        static_cast<int>(N),
        static_cast<int>(K),
        static_cast<float>(input_scale),
        static_cast<float>(weight_scale)
    );

    TORCH_CHECK(
        err == cudaSuccess,
        "quantized_linear_cuda_device failed: ",
        cudaGetErrorString(err)
    );

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "quantized_linear",
        &quantized_linear,
        "INT8 quantized Linear CUDA operator"
    );
}
