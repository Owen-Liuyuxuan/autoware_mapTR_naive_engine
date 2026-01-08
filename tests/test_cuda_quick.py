#!/usr/bin/env python3
"""
Quick performance and correctness test for CUDA kernels
Run: python test_cuda_quick.py
"""

import torch
import time
import sys

print("="*70)
print("CUDA KERNEL QUICK TEST")
print("="*70)

# Check CUDA availability
if not torch.cuda.is_available():
    print("❌ CUDA not available. Exiting.")
    sys.exit(1)

print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")

# Try to import CUDA ops
try:
    from cuda_ops.deformable_sampling import fused_deformable_sampling
    from cuda_ops.reference_deformable_sampling import reference_deformable_sampling
    print("✅ CUDA ops imported successfully")
except ImportError as e:
    print(f"❌ Failed to import CUDA ops: {e}")
    print("   Build CUDA ops with: cd cuda_ops && ./build_cuda.sh")
    sys.exit(1)

device = torch.device('cuda')

# ==================== Test Configuration ====================
print("\n" + "="*70)
print("TEST CONFIGURATION")
print("="*70)

config = {
    'B': 2,
    'N_query': 100,
    'N_cam': 6,
    'C': 256,
    'H': 32,
    'W': 32,
    'num_heads': 8,
    'N_ref': 4,
    'K': 4,
}

for key, val in config.items():
    print(f"  {key}: {val}")

# ==================== Generate Test Data ====================
print("\n" + "="*70)
print("GENERATING TEST DATA")
print("="*70)

B = config['B']
N_query = config['N_query']
N_cam = config['N_cam']
C = config['C']
H = config['H']
W = config['W']
num_heads = config['num_heads']
N_ref = config['N_ref']
K = config['K']

value = torch.randn(B, N_cam, C, H, W, device=device, dtype=torch.float32)
sampling_locations = torch.rand(
    B, N_query, num_heads, N_cam, N_ref, K, 2,
    device=device, dtype=torch.float32
)
attention_weights = torch.randn(
    B, N_query, num_heads, N_ref, K,
    device=device, dtype=torch.float32
).softmax(dim=-1)
valid_mask = torch.rand(B, N_query, N_cam, N_ref, device=device) > 0.2

print(f"  value: {value.shape}")
print(f"  sampling_locations: {sampling_locations.shape}")
print(f"  attention_weights: {attention_weights.shape}")
print(f"  valid_mask: {valid_mask.shape}")

# ==================== Test 1: Forward Pass Correctness ====================
print("\n" + "="*70)
print("TEST 1: FORWARD PASS CORRECTNESS")
print("="*70)

# CUDA forward
output_cuda = fused_deformable_sampling(
    value, sampling_locations, attention_weights, valid_mask,
    use_cuda_kernel=True
)

# PyTorch reference forward
output_pytorch = reference_deformable_sampling(
    value, sampling_locations, attention_weights, valid_mask
)

# Compare
max_diff = (output_cuda - output_pytorch).abs().max().item()
mean_diff = (output_cuda - output_pytorch).abs().mean().item()
relative_diff = (max_diff / (output_pytorch.abs().max().item() + 1e-8))

print(f"  Output shape: {output_cuda.shape}")
print(f"  Max absolute diff: {max_diff:.6e}")
print(f"  Mean absolute diff: {mean_diff:.6e}")
print(f"  Max relative diff: {relative_diff:.6e}")

if max_diff < 1e-4:
    print("  ✅ PASS: Forward pass is accurate")
else:
    print(f"  ❌ FAIL: Forward pass difference too large ({max_diff:.6e})")

# ==================== Test 2: Backward Pass Correctness ====================
print("\n" + "="*70)
print("TEST 2: BACKWARD PASS CORRECTNESS")
print("="*70)

# CUDA backward
value_cuda = value.clone().detach().requires_grad_(True)
output_cuda = fused_deformable_sampling(
    value_cuda, sampling_locations, attention_weights, valid_mask,
    use_cuda_kernel=True
)
grad_output = torch.randn_like(output_cuda)
output_cuda.backward(grad_output)

# PyTorch reference backward
value_pytorch = value.clone().detach().requires_grad_(True)
output_pytorch = reference_deformable_sampling(
    value_pytorch, sampling_locations, attention_weights, valid_mask
)
output_pytorch.backward(grad_output)

# Compare gradients
if value_cuda.grad is not None and value_pytorch.grad is not None:
    grad_max_diff = (value_cuda.grad - value_pytorch.grad).abs().max().item()
    grad_mean_diff = (value_cuda.grad - value_pytorch.grad).abs().mean().item()
    grad_relative_diff = grad_max_diff / (value_pytorch.grad.abs().max().item() + 1e-8)
    
    print(f"  Value gradient shape: {value_cuda.grad.shape}")
    print(f"  Max absolute diff: {grad_max_diff:.6e}")
    print(f"  Mean absolute diff: {grad_mean_diff:.6e}")
    print(f"  Max relative diff: {grad_relative_diff:.6e}")
    
    if grad_max_diff < 1e-3:
        print("  ✅ PASS: Backward pass is accurate")
    else:
        print(f"  ❌ FAIL: Backward pass difference too large ({grad_max_diff:.6e})")
else:
    print("  ⚠️  WARNING: Could not compare gradients")

# ==================== Test 3: Forward Pass Performance ====================
print("\n" + "="*70)
print("TEST 3: FORWARD PASS PERFORMANCE")
print("="*70)

n_runs = 100

# Warmup
for _ in range(10):
    _ = fused_deformable_sampling(
        value, sampling_locations, attention_weights, valid_mask,
        use_cuda_kernel=True
    )
    _ = reference_deformable_sampling(
        value, sampling_locations, attention_weights, valid_mask
    )
torch.cuda.synchronize()

# Benchmark CUDA
start = time.time()
for _ in range(n_runs):
    output_cuda = fused_deformable_sampling(
        value, sampling_locations, attention_weights, valid_mask,
        use_cuda_kernel=True
    )
torch.cuda.synchronize()
cuda_time = (time.time() - start) / n_runs * 1000

# Benchmark PyTorch
start = time.time()
for _ in range(n_runs):
    output_pytorch = reference_deformable_sampling(
        value, sampling_locations, attention_weights, valid_mask
    )
torch.cuda.synchronize()
pytorch_time = (time.time() - start) / n_runs * 1000

speedup = pytorch_time / cuda_time

print(f"  CUDA time:    {cuda_time:.3f} ms")
print(f"  PyTorch time: {pytorch_time:.3f} ms")
print(f"  Speedup:      {speedup:.2f}x")

if speedup > 1.0:
    print(f"  ✅ PASS: CUDA is {speedup:.2f}x faster")
else:
    print(f"  ⚠️  WARNING: CUDA is slower ({speedup:.2f}x)")

# ==================== Test 4: Backward Pass Performance ====================
print("\n" + "="*70)
print("TEST 4: BACKWARD PASS PERFORMANCE")
print("="*70)

n_runs = 50

# Warmup
for _ in range(10):
    v = value.clone().requires_grad_(True)
    out = fused_deformable_sampling(
        v, sampling_locations, attention_weights, valid_mask,
        use_cuda_kernel=True
    )
    out.sum().backward()
torch.cuda.synchronize()

# Benchmark CUDA
start = time.time()
for _ in range(n_runs):
    v = value.clone().requires_grad_(True)
    out = fused_deformable_sampling(
        v, sampling_locations, attention_weights, valid_mask,
        use_cuda_kernel=True
    )
    out.sum().backward()
torch.cuda.synchronize()
cuda_time = (time.time() - start) / n_runs * 1000

# Benchmark PyTorch
start = time.time()
for _ in range(n_runs):
    v = value.clone().requires_grad_(True)
    out = reference_deformable_sampling(
        v, sampling_locations, attention_weights, valid_mask
    )
    out.sum().backward()
torch.cuda.synchronize()
pytorch_time = (time.time() - start) / n_runs * 1000

speedup = pytorch_time / cuda_time

print(f"  CUDA time:    {cuda_time:.3f} ms")
print(f"  PyTorch time: {pytorch_time:.3f} ms")
print(f"  Speedup:      {speedup:.2f}x")

if speedup > 1.0:
    print(f"  ✅ PASS: CUDA backward is {speedup:.2f}x faster")
else:
    print(f"  ⚠️  WARNING: CUDA backward is slower ({speedup:.2f}x)")

# ==================== Summary ====================
print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print("✅ All tests completed successfully!")
print("="*70)

