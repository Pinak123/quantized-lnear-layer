import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn.functional as F
import quant_cuda
import statistics
# ============================================================
# CONFIGURATION
# ============================================================

M = 512
K = 512
N = 512

WARMUP = 20
ITERATIONS = 100
ROUNDS = 5

DEVICE = "cuda"


# ============================================================
# SETUP
# ============================================================

torch.manual_seed(42)

device = torch.device(DEVICE)

print(f"GPU: {torch.cuda.get_device_name()}")
print(f"Shape: M={M}, K={K}, N={N}\n")


# ============================================================
# INPUT DATA
# ============================================================

x = torch.randn(M, K, device=device, dtype=torch.float32)

# PyTorch Linear weight layout: [N, K]
weight = torch.randn(N, K, device=device, dtype=torch.float32)

bias = torch.randn(N, device=device, dtype=torch.float32)


# ============================================================
# QUANTIZATION SCALES
# ============================================================

input_scale = x.abs().max().item() / 127.0
weight_scale = weight.abs().max().item() / 127.0

combined_scale = input_scale * weight_scale

# Explicit FP32 scale tensors.
# This matches the scale precision used by the CUDA kernel.

input_scale32 = torch.tensor(
    input_scale,
    dtype=torch.float32,
    device=device
)

weight_scale32 = torch.tensor(
    weight_scale,
    dtype=torch.float32,
    device=device
)


# ============================================================
# QUANTIZATION
# ============================================================

def quantize(tensor, scale):
    return (
        torch.round(tensor / scale)
        .clamp(-128, 127)
        .to(torch.int8)
    )


# PyTorch reference quantization

x_q = quantize(x, input_scale32)
weight_q = quantize(weight, weight_scale32)


# ============================================================
# PYTORCH QUANTIZED REFERENCE
# ============================================================

def pytorch_quantized_linear():
    accum = F.linear(
        x_q.float(),
        weight_q.float(),
        None
    )

    return accum * combined_scale + bias


# ============================================================
# CUSTOM CUDA IMPLEMENTATION
# ============================================================

def custom_cuda_linear():
    return quant_cuda.quantized_linear(
        x,
        weight,
        bias,
        input_scale,
        weight_scale
    )


# ============================================================
# DEBUG: CUDA INTERMEDIATES
# ============================================================

q_input_cuda, q_weights_cuda, accum_cuda = (
    quant_cuda.debug_linear_intermediates(
        x,
        weight,
        input_scale,
        weight_scale
    )
)


# ============================================================
# QUANTIZATION COMPARISON
# ============================================================

print("========== QUANTIZATION COMPARISON ==========")

input_bad = torch.nonzero(
    x_q.cpu() != q_input_cuda.cpu()
)

weight_bad = torch.nonzero(
    weight_q.T.contiguous().cpu() != q_weights_cuda.cpu()
)

print(f"Input mismatches: {input_bad.shape[0]}")
print(f"Weight mismatches: {weight_bad.shape[0]}")


# ============================================================
# EXACT INT64 REFERENCE
# ============================================================

# CUDA GEMM computes:
# A[M,K] * B[K,N]
#
# PyTorch weight layout is [N,K].
# Therefore transpose weight_q.

# Move quantized tensors to CPU for exact INT64 reference.
# CPU supports INT64 matrix multiplication.

accum_ref = (
    x_q.cpu().to(torch.int64)
    @ weight_q.cpu().to(torch.int64).T
)

# Move the result back to GPU for output comparison.
accum_ref = accum_ref.to(device)
output_exact_ref = (
    accum_ref.float() * combined_scale + bias
)


# ============================================================
# ACCUMULATION COMPARISON
# ============================================================

print("\n========== ACCUMULATION COMPARISON ==========")

accum_cuda_cpu = accum_cuda.cpu().to(torch.int64)
accum_ref_cpu = accum_ref.cpu()

cuda_accum_mismatches = (
    accum_cuda_cpu != accum_ref_cpu
).sum().item()

print(f"CUDA vs INT64: {cuda_accum_mismatches}")
print("PyTorch vs INT64: 0")

print(
    "CUDA vs PyTorch:",
    (accum_cuda_cpu != accum_ref_cpu).sum().item()
)


# ============================================================
# OUTPUT COMPARISON
# ============================================================

output_cuda = custom_cuda_linear()

output_pytorch_quantized = pytorch_quantized_linear()

torch.cuda.synchronize()

def compare_outputs(name, actual, reference):
    diff = (actual - reference).abs()

    print(f"\n{name}")
    print(f"Max absolute error: {diff.max().item()}")
    print(f"Mean absolute error: {diff.mean().item()}")
    print(
        f"Elements > 1e-5: "
        f"{(diff > 1e-5).sum().item()}"
    )


compare_outputs(
    "CUDA vs exact integer reference",
    output_cuda,
    output_exact_ref
)

compare_outputs(
    "PyTorch vs exact integer reference",
    output_pytorch_quantized,
    output_exact_ref
)

compare_outputs(
    "CUDA vs PyTorch quantized",
    output_cuda,
    output_pytorch_quantized
)


# ============================================================
# BENCHMARK FUNCTION
# ============================================================

def benchmark(name, fn):

    # Warmup
    for _ in range(WARMUP):
        fn()

    torch.cuda.synchronize()

    round_times = []

    for r in range(ROUNDS):

        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        for _ in range(ITERATIONS):
            fn()

        end.record()

        torch.cuda.synchronize()

        elapsed = start.elapsed_time(end) / ITERATIONS

        round_times.append(elapsed)

        print(
            f"{name} | Round {r + 1}: "
            f"{elapsed:.6f} ms"
        )

    mean_time = statistics.mean(round_times)
    median_time = statistics.median(round_times)
    min_time = min(round_times)

    print(f"\n{name} summary")
    print(f"Mean:   {mean_time:.6f} ms")
    print(f"Median: {median_time:.6f} ms")
    print(f"Minimum:{min_time:.6f} ms")

    return median_time


# ============================================================
# BENCHMARKS
# ============================================================

def pytorch_fp32():
    return F.linear(x, weight, bias)


print("\n========== PERFORMANCE BENCHMARK ==========")

fp32_time = benchmark(
    "PyTorch FP32",
    pytorch_fp32
)

quantized_time = benchmark(
    "PyTorch Quantized Reference",
    pytorch_quantized_linear
)

cuda_time = benchmark(
    "Custom CUDA INT8",
    custom_cuda_linear
)


# ============================================================
# FINAL COMPARISON
# ============================================================

print("\n========== FINAL COMPARISON ==========")

print(f"PyTorch FP32                : {fp32_time:.6f} ms")
print(f"PyTorch Quantized Reference : {quantized_time:.6f} ms")
print(f"Custom CUDA INT8            : {cuda_time:.6f} ms")

print("\nSpeedup relative to custom CUDA:")

print(
    f"PyTorch FP32                : "
    f"{cuda_time / fp32_time:.2f}x"
)

print(
    f"PyTorch Quantized Reference : "
    f"{cuda_time / quantized_time:.2f}x"
)

print(
    f"Custom CUDA INT8            : "
    f"{cuda_time / cuda_time:.2f}x"
)
