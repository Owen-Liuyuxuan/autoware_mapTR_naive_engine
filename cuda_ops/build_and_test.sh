#!/bin/bash
# Build and test CUDA extensions for BEVFormer

set -e  # Exit on error

echo "=================================="
echo "BEVFormer CUDA Extension Builder"
echo "=================================="

# Check CUDA availability
if ! command -v nvcc &> /dev/null; then
    echo "ERROR: nvcc not found. Please install CUDA toolkit."
    echo "Add CUDA to PATH: export PATH=/usr/local/cuda/bin:\$PATH"
    exit 1
fi

echo "CUDA Version: $(nvcc --version | grep release | awk '{print $5}' | cut -c2-)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo ""

# Navigate to cuda_ops directory
cd "$(dirname "$0")"
CUDA_OPS_DIR="$(pwd)"

echo "Building CUDA extensions in: $CUDA_OPS_DIR"
echo ""

# Clean previous builds
echo "Cleaning previous builds..."
rm -rf build/ *.so *.egg-info
python setup.py clean --all 2>/dev/null || true

# Build extensions
echo ""
echo "Building CUDA extensions..."
python setup.py build_ext --inplace

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ CUDA extensions built successfully!"
    echo ""
    
    # Verify build
    echo "Verifying build..."
    if [ -f "pillar_projection_cuda*.so" ] || [ -f "build/lib*/pillar_projection_cuda*.so" ]; then
        echo "  ✅ pillar_projection_cuda compiled"
    else
        echo "  ⚠️  pillar_projection_cuda not found"
    fi
    
    if [ -f "deformable_sampling_cuda*.so" ] || [ -f "build/lib*/deformable_sampling_cuda*.so" ]; then
        echo "  ✅ deformable_sampling_cuda compiled"
    else
        echo "  ⚠️  deformable_sampling_cuda not found"
    fi
    
    echo ""
    echo "Running tests..."
    cd "$CUDA_OPS_DIR"
    PYTHONPATH="$(dirname $(dirname $CUDA_OPS_DIR))" python tests/test_cuda_ops.py
    
else
    echo ""
    echo "❌ Build failed!"
    exit 1
fi

