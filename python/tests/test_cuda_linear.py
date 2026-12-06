
import sys
from pathlib import Path

# Make the project root importable regardless of the working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F
import quant_cuda


def quantize_reference(tensor, scale):
    q = torch.round(tensor / scale)
    q = torch.clamp(q, -128, 127)
    return q.to(torch.int8)


def test_linear(M, K, N):
    # Reproducible input for each test configuration.
    torch.manual_seed(42 + M + K + N)

    device = "cuda"
    input_scale = 0.02
    weight_scale = 0.02

    # PyTorch Linear layout: weights [N, K].
    x = torch.randn(M, K, device=device, dtype=torch.float32)
    weight = torch.randn(N, K, device=device, dtype=torch.float32)
    bias = torch.randn(N, device=device, dtype=torch.float32)

    # Independent quantized reference.
    x_q = quantize_reference(x, input_scale)
    weight_q = quantize_reference(weight, weight_scale)

    output_quant_ref = F.linear(
        x_q.float(),
        weight_q.float(),
        None
    ) * (input_scale * weight_scale) + bias

    # Custom CUDA implementation.
    output_cuda = quant_cuda.quantized_linear(
        x,
        weight,
        bias,
        input_scale,
        weight_scale
    )

    torch.cuda.synchronize()

    # Validate output shape and finite values.
    assert output_cuda.shape == (M, N), (
        f"Wrong output shape: {output_cuda.shape}"
    )

    assert torch.isfinite(output_cuda).all(), (
        "Output contains NaN or Inf"
    )

    # Compare CUDA implementation with quantized reference.
    torch.testing.assert_close(
        output_cuda,
        output_quant_ref,
        rtol=1e-5,
        atol=1e-5
    )

    max_error = (output_cuda - output_quant_ref).abs().max().item()
    mean_error = (output_cuda - output_quant_ref).abs().mean().item()

    print(
        f"PASSED | M={M:3}, K={K:3}, N={N:3} "
        f"| max_err={max_error:.3e} "
        f"| mean_err={mean_error:.3e}"
    )


def main():
    test_cases = [
        (1, 1, 1),
        (16, 31, 17),
        (32, 32, 32),
        (33, 33, 33),
        (35, 45, 37),
        (64, 65, 64),
    ]

    print("\nRunning quantized Linear correctness tests\n")

    passed = 0

    for M, K, N in test_cases:
        test_linear(M, K, N)
        passed += 1

    print(f"\nAll tests passed: {passed}/{len(test_cases)}")


if __name__ == "__main__":
    main()
