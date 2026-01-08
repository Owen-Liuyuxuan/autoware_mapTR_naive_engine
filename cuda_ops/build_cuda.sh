#!/bin/bash

# Build script for CUDA extensions
# Usage: ./build_cuda.sh

set -e  # Exit on error

echo "========================================="
echo "Building BEVFormer CUDA Extensions"
echo "========================================="

# Check CUDA availability
if ! command -v nvcc &> /dev/null; then
    echo "ERROR: nvcc not found. Please ensure CUDA is installed and in PATH."
    exit 1
fi

echo "CUDA compiler: $(which nvcc)"
echo "CUDA version: $(nvcc --version | grep release)"

# Navigate to cuda_ops directory
cd "$(dirname "$0")"

echo ""
echo "Building extensions..."
python setup.py build_ext --inplace

echo ""
echo "========================================="
echo "Build completed successfully!"
echo "========================================="
echo ""
echo "To test the CUDA kernels, run:"
echo "  python ../tests/test_cuda_correctness.py"

