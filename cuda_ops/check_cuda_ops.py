#!/usr/bin/env python3
"""
Check CUDA Operations Availability

Run this script to check if custom CUDA operations are properly built and available.

Usage:
    python -m bevformer_map.cuda_ops.check_cuda_ops
"""

import sys
import torch


def check_cuda_ops() -> dict:
    """
    Check availability of all custom CUDA operations
    
    Returns:
        Dict with status of each CUDA operation
    """
    status = {
        'torch_cuda_available': torch.cuda.is_available(),
        'deformable_sampling_cuda': False,
        'pillar_projection_cuda': False,
    }
    
    if torch.cuda.is_available():
        status['cuda_device'] = torch.cuda.get_device_name(0)
        status['cuda_capability'] = torch.cuda.get_device_capability(0)
        status['cuda_memory_gb'] = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    
    # Check deformable sampling
    try:
        from cuda_ops.deformable_sampling import CUDA_AVAILABLE
        status['deformable_sampling_cuda'] = CUDA_AVAILABLE
    except ImportError as e:
        status['deformable_sampling_error'] = str(e)
    
    # Check if the compiled module exists
    try:
        import deformable_sampling_cuda
        status['deformable_sampling_jit'] = True
    except ImportError:
        status['deformable_sampling_jit'] = False
    
    return status


def print_status_report(status: dict) -> bool:
    """
    Print a formatted status report
    
    Returns:
        True if all CUDA ops are available
    """
    print("="*70)
    print("CUDA Operations Status Check")
    print("="*70)
    print()
    
    # PyTorch CUDA
    if status['torch_cuda_available']:
        print("✅ PyTorch CUDA: Available")
        print(f"   Device: {status.get('cuda_device', 'Unknown')}")
        print(f"   Compute Capability: {status.get('cuda_capability', 'Unknown')}")
        print(f"   Memory: {status.get('cuda_memory_gb', 0):.1f} GB")
    else:
        print("❌ PyTorch CUDA: NOT AVAILABLE")
        print("   Training will use CPU (very slow)")
    
    print()
    
    # Deformable Sampling CUDA
    if status['deformable_sampling_cuda']:
        print("✅ Deformable Sampling CUDA: ENABLED")
        print("   Using optimized CUDA kernel for spatial cross-attention")
    else:
        print("❌ Deformable Sampling CUDA: NOT AVAILABLE")
        print("   Using SLOW PyTorch fallback with nested Python loops")
        print()
        print("   ⚠️  This causes 5-10x slower training!")
        print()
        print("   To fix, build CUDA ops:")
        print("   ```")
        print("   cd bevformer_map/cuda_ops")
        print("   bash build_cuda.sh")
        print("   ```")
        if 'deformable_sampling_error' in status:
            print(f"   Error: {status['deformable_sampling_error']}")
    
    print()
    print("="*70)
    
    # Overall status
    all_available = (
        status['torch_cuda_available'] and
        status['deformable_sampling_cuda']
    )
    
    if all_available:
        print("✅ All CUDA operations available - optimal performance")
    else:
        print("⚠️  Some CUDA operations not available - degraded performance")
    
    print("="*70)
    
    return all_available


def main():
    status = check_cuda_ops()
    all_ok = print_status_report(status)
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()

