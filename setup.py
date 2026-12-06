
from setuptools import setup
from torch.utils.cpp_extension import ( # type: ignore
    BuildExtension,
    CUDAExtension,
)

setup(
    name="quant_cuda",
    ext_modules=[
        CUDAExtension(
            name="quant_cuda",
            sources=[
                "bindings/torch_extension.cpp",
                "src/linear.cu",
                "src/quantize.cu",
                "src/gemm.cu",
                "src/output.cu",
            ],
            include_dirs=["include"],
            extra_compile_args={
                "cxx": [
                    "-O2",
                    "-std=c++20",
                ],
                "nvcc": [
                    "-O2",
                    "-std=c++20",
                    "-arch=sm_86",
                ],
            },
        )
    ],
    cmdclass={
        "build_ext": BuildExtension
    },
)
