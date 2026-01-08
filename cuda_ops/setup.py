"""
Setup script for building CUDA extensions for BEVFormer

Builds:
1. deformable_sampling_cuda - Fused deformable sampling with forward and backward
2. pillar_projection_cuda - Multi-camera pillar projection
"""

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import torch
import os

# Get CUDA compute capability
if torch.cuda.is_available():
    cuda_cap = torch.cuda.get_device_capability()
    arch_flag = f'-arch=sm_{cuda_cap[0]}{cuda_cap[1]}'
else:
    print("WARNING: CUDA not available. Extensions will not be built.")
    arch_flag = '-arch=sm_75'  # Default to Turing

# Common compile flags
cxx_flags = ['-O3', '-std=c++17']
nvcc_flags = [
    '-O3',
    '--use_fast_math',
    '-std=c++17',
    arch_flag,
    '--expt-relaxed-constexpr',
    '-lineinfo',  # For profiling
    '--ptxas-options=-v'  # Verbose register usage
]

setup(
    name='bevformer_cuda_ops',
    ext_modules=[
        CUDAExtension(
            name='deformable_sampling_cuda',
            sources=[
                'deformable_sampling.cu',
                'deformable_sampling_bindings.cpp'
            ],
            extra_compile_args={
                'cxx': cxx_flags,
                'nvcc': nvcc_flags
            }
        ),
        CUDAExtension(
            name='pillar_projection_cuda',
            sources=[
                'pillar_projection.cu',
                'pillar_projection_bindings.cpp'
            ],
            extra_compile_args={
                'cxx': cxx_flags,
                'nvcc': nvcc_flags
            }
        ),
    ],
    cmdclass={'build_ext': BuildExtension},
    install_requires=['torch']
)
