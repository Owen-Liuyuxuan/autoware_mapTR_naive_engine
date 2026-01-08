"""
Comprehensive unit tests for CUDA kernel performance and correctness

Tests:
1. Forward pass correctness (CUDA vs PyTorch reference)
2. Backward pass correctness (gradient check)
3. Performance benchmarks (speed comparison)
4. Numerical stability tests
"""

import torch
import pytest
import time
import numpy as np
from typing import Dict, Tuple

# Try to import CUDA ops
try:
    from cuda_ops.deformable_sampling import (
        fused_deformable_sampling,
        FusedDeformableSampling,
    )
    from cuda_ops.reference_deformable_sampling import (
        reference_deformable_sampling
    )
    CUDA_OPS_AVAILABLE = True
except ImportError:
    CUDA_OPS_AVAILABLE = False
    print("Warning: CUDA ops not available. Skipping CUDA tests.")

try:
    from cuda_ops.pillar_projection import (
        fused_pillar_projection,
        FusedPillarProjection,
    )
    PILLAR_PROJECTION_AVAILABLE = True
except ImportError:
    PILLAR_PROJECTION_AVAILABLE = False


# ==================== Test Fixtures ====================

@pytest.fixture
def device():
    """Get CUDA device if available"""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@pytest.fixture
def small_config():
    """Small configuration for quick tests"""
    return {
        'B': 2,
        'N_query': 10,
        'N_cam': 2,
        'C': 64,
        'H': 16,
        'W': 16,
        'num_heads': 4,
        'N_ref': 2,
        'K': 2,
    }


@pytest.fixture
def standard_config():
    """Standard configuration matching BEVFormer"""
    return {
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


@pytest.fixture
def large_config():
    """Large configuration for performance testing"""
    return {
        'B': 4,
        'N_query': 200,
        'N_cam': 6,
        'C': 256,
        'H': 64,
        'W': 64,
        'num_heads': 8,
        'N_ref': 4,
        'K': 4,
    }


def generate_test_data(config: Dict, device: torch.device) -> Tuple:
    """Generate random test data for deformable sampling"""
    B = config['B']
    N_query = config['N_query']
    N_cam = config['N_cam']
    C = config['C']
    H = config['H']
    W = config['W']
    num_heads = config['num_heads']
    N_ref = config['N_ref']
    K = config['K']
    
    # Generate random data
    value = torch.randn(B, N_cam, C, H, W, device=device, dtype=torch.float32)
    
    # Sampling locations in [0, 1]
    sampling_locations = torch.rand(
        B, N_query, num_heads, N_cam, N_ref, K, 2,
        device=device, dtype=torch.float32
    )
    
    # Attention weights (softmax normalized)
    attention_weights = torch.randn(
        B, N_query, num_heads, N_ref, K,
        device=device, dtype=torch.float32
    )
    attention_weights = attention_weights.softmax(dim=-1)
    
    # Valid mask (some projections invalid)
    valid_mask = torch.rand(B, N_query, N_cam, N_ref, device=device) > 0.2
    
    return value, sampling_locations, attention_weights, valid_mask


# ==================== Correctness Tests ====================

@pytest.mark.skipif(not CUDA_OPS_AVAILABLE, reason="CUDA ops not available")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestDeformableSamplingCorrectness:
    """Test correctness of CUDA implementation vs PyTorch reference"""
    
    def test_forward_pass_small(self, small_config, device):
        """Test forward pass on small input"""
        value, sampling_locations, attention_weights, valid_mask = \
            generate_test_data(small_config, device)
        
        # CUDA forward
        output_cuda = fused_deformable_sampling(
            value, sampling_locations, attention_weights, valid_mask,
            use_cuda_kernel=True
        )
        
        # PyTorch reference forward
        output_pytorch = reference_deformable_sampling(
            value, sampling_locations, attention_weights, valid_mask
        )
        
        # Check shapes
        assert output_cuda.shape == output_pytorch.shape, \
            f"Shape mismatch: {output_cuda.shape} vs {output_pytorch.shape}"
        
        # Check values (allow some numerical error)
        max_diff = (output_cuda - output_pytorch).abs().max().item()
        mean_diff = (output_cuda - output_pytorch).abs().mean().item()
        
        print(f"\nForward pass (small):")
        print(f"  Max diff: {max_diff:.6f}")
        print(f"  Mean diff: {mean_diff:.6f}")
        
        assert max_diff < 1e-4, f"Max difference too large: {max_diff}"
        assert mean_diff < 1e-5, f"Mean difference too large: {mean_diff}"
    
    def test_forward_pass_standard(self, standard_config, device):
        """Test forward pass on standard BEVFormer configuration"""
        value, sampling_locations, attention_weights, valid_mask = \
            generate_test_data(standard_config, device)
        
        # CUDA forward
        output_cuda = fused_deformable_sampling(
            value, sampling_locations, attention_weights, valid_mask,
            use_cuda_kernel=True
        )
        
        # PyTorch reference forward
        output_pytorch = reference_deformable_sampling(
            value, sampling_locations, attention_weights, valid_mask
        )
        
        # Check values
        max_diff = (output_cuda - output_pytorch).abs().max().item()
        mean_diff = (output_cuda - output_pytorch).abs().mean().item()
        
        print(f"\nForward pass (standard):")
        print(f"  Max diff: {max_diff:.6f}")
        print(f"  Mean diff: {mean_diff:.6f}")
        
        assert max_diff < 1e-4, f"Max difference too large: {max_diff}"
        assert mean_diff < 1e-5, f"Mean difference too large: {mean_diff}"
    
    def test_backward_pass_gradcheck(self, small_config, device):
        """Test backward pass using torch.autograd.gradcheck"""
        pytest.skip("Gradcheck requires double precision, CUDA kernel is float32 only")
        
        value, sampling_locations, attention_weights, valid_mask = \
            generate_test_data(small_config, device)
        
        # Make tensors require grad
        value.requires_grad_(True)
        sampling_locations.requires_grad_(True)
        attention_weights.requires_grad_(True)
        
        # Use double precision for gradcheck
        value = value.double()
        sampling_locations = sampling_locations.double()
        attention_weights = attention_weights.double()
        
        def func(val, locs, weights):
            return fused_deformable_sampling(
                val, locs, weights, valid_mask,
                use_cuda_kernel=True
            )
        
        # Run gradcheck
        result = torch.autograd.gradcheck(
            func,
            (value, sampling_locations, attention_weights),
            eps=1e-4,
            atol=1e-3,
            rtol=1e-3,
        )
        
        print(f"\nGradcheck result: {result}")
        assert result, "Gradcheck failed"
    
    def test_backward_pass_comparison(self, small_config, device):
        """Test backward pass by comparing gradients with PyTorch reference"""
        value, sampling_locations, attention_weights, valid_mask = \
            generate_test_data(small_config, device)
        
        # === CUDA backward ===
        value_cuda = value.clone().detach().requires_grad_(True)
        sampling_locations_cuda = sampling_locations.clone().detach().requires_grad_(True)
        attention_weights_cuda = attention_weights.clone().detach().requires_grad_(True)
        
        output_cuda = fused_deformable_sampling(
            value_cuda, sampling_locations_cuda, attention_weights_cuda, valid_mask,
            use_cuda_kernel=True
        )
        
        # Backward
        grad_output = torch.randn_like(output_cuda)
        output_cuda.backward(grad_output)
        
        # === PyTorch reference backward ===
        value_pytorch = value.clone().detach().requires_grad_(True)
        sampling_locations_pytorch = sampling_locations.clone().detach().requires_grad_(True)
        attention_weights_pytorch = attention_weights.clone().detach().requires_grad_(True)
        
        output_pytorch = reference_deformable_sampling(
            value_pytorch, sampling_locations_pytorch, attention_weights_pytorch, valid_mask
        )
        
        # Backward
        output_pytorch.backward(grad_output)
        
        # === Compare gradients ===
        print("\nBackward pass gradient comparison:")
        
        # Value gradients
        if value_cuda.grad is not None and value_pytorch.grad is not None:
            grad_value_diff_max = (value_cuda.grad - value_pytorch.grad).abs().max().item()
            grad_value_diff_mean = (value_cuda.grad - value_pytorch.grad).abs().mean().item()
            print(f"  Value grad - Max diff: {grad_value_diff_max:.6f}, Mean diff: {grad_value_diff_mean:.6f}")
            assert grad_value_diff_max < 1e-3, f"Value grad max diff too large: {grad_value_diff_max}"
        
        # Sampling location gradients
        if sampling_locations_cuda.grad is not None and sampling_locations_pytorch.grad is not None:
            grad_loc_diff_max = (sampling_locations_cuda.grad - sampling_locations_pytorch.grad).abs().max().item()
            grad_loc_diff_mean = (sampling_locations_cuda.grad - sampling_locations_pytorch.grad).abs().mean().item()
            print(f"  Sampling loc grad - Max diff: {grad_loc_diff_max:.6f}, Mean diff: {grad_loc_diff_mean:.6f}")
            assert grad_loc_diff_max < 1e-3, f"Sampling loc grad max diff too large: {grad_loc_diff_max}"
        
        # Attention weight gradients
        if attention_weights_cuda.grad is not None and attention_weights_pytorch.grad is not None:
            grad_weight_diff_max = (attention_weights_cuda.grad - attention_weights_pytorch.grad).abs().max().item()
            grad_weight_diff_mean = (attention_weights_cuda.grad - attention_weights_pytorch.grad).abs().mean().item()
            print(f"  Attention weight grad - Max diff: {grad_weight_diff_max:.6f}, Mean diff: {grad_weight_diff_mean:.6f}")
            assert grad_weight_diff_max < 1e-3, f"Attention weight grad max diff too large: {grad_weight_diff_max}"
    
    def test_boundary_sampling(self, small_config, device):
        """Test sampling at image boundaries"""
        value, _, attention_weights, valid_mask = \
            generate_test_data(small_config, device)
        
        B, N_query, num_heads, N_cam, N_ref, K, _ = attention_weights.shape[0], \
            small_config['N_query'], small_config['num_heads'], small_config['N_cam'], \
            small_config['N_ref'], small_config['K'], 2
        
        # Create sampling locations at boundaries
        sampling_locations = torch.zeros(
            B, N_query, num_heads, N_cam, N_ref, K, 2,
            device=device, dtype=torch.float32
        )
        sampling_locations[..., 0, 0, :] = torch.tensor([0.0, 0.0])  # Top-left
        sampling_locations[..., 0, 1, :] = torch.tensor([1.0, 0.0])  # Top-right
        sampling_locations[..., 1, 0, :] = torch.tensor([0.0, 1.0])  # Bottom-left
        sampling_locations[..., 1, 1, :] = torch.tensor([1.0, 1.0])  # Bottom-right
        
        # CUDA forward
        output_cuda = fused_deformable_sampling(
            value, sampling_locations, attention_weights, valid_mask,
            use_cuda_kernel=True
        )
        
        # PyTorch reference forward
        output_pytorch = reference_deformable_sampling(
            value, sampling_locations, attention_weights, valid_mask
        )
        
        # Check for NaN
        assert not torch.isnan(output_cuda).any(), "CUDA output contains NaN"
        assert not torch.isnan(output_pytorch).any(), "PyTorch output contains NaN"
        
        # Compare
        max_diff = (output_cuda - output_pytorch).abs().max().item()
        print(f"\nBoundary sampling - Max diff: {max_diff:.6f}")
        assert max_diff < 1e-4, f"Boundary sampling max diff too large: {max_diff}"


# ==================== Performance Tests ====================

@pytest.mark.skipif(not CUDA_OPS_AVAILABLE, reason="CUDA ops not available")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestDeformableSamplingPerformance:
    """Test performance of CUDA implementation"""
    
    def benchmark_forward(self, config: Dict, device: torch.device, n_runs: int = 100) -> Dict:
        """Benchmark forward pass"""
        value, sampling_locations, attention_weights, valid_mask = \
            generate_test_data(config, device)
        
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
        cuda_time = (time.time() - start) / n_runs
        
        # Benchmark PyTorch
        start = time.time()
        for _ in range(n_runs):
            output_pytorch = reference_deformable_sampling(
                value, sampling_locations, attention_weights, valid_mask
            )
        torch.cuda.synchronize()
        pytorch_time = (time.time() - start) / n_runs
        
        return {
            'cuda_time_ms': cuda_time * 1000,
            'pytorch_time_ms': pytorch_time * 1000,
            'speedup': pytorch_time / cuda_time,
        }
    
    def benchmark_backward(self, config: Dict, device: torch.device, n_runs: int = 100) -> Dict:
        """Benchmark backward pass"""
        value, sampling_locations, attention_weights, valid_mask = \
            generate_test_data(config, device)
        
        # Warmup
        for _ in range(10):
            v = value.clone().requires_grad_(True)
            out = fused_deformable_sampling(
                v, sampling_locations, attention_weights, valid_mask,
                use_cuda_kernel=True
            )
            out.sum().backward()
            
            v = value.clone().requires_grad_(True)
            out = reference_deformable_sampling(
                v, sampling_locations, attention_weights, valid_mask
            )
            out.sum().backward()
        
        torch.cuda.synchronize()
        
        # Benchmark CUDA backward
        start = time.time()
        for _ in range(n_runs):
            v = value.clone().requires_grad_(True)
            out = fused_deformable_sampling(
                v, sampling_locations, attention_weights, valid_mask,
                use_cuda_kernel=True
            )
            out.sum().backward()
        torch.cuda.synchronize()
        cuda_time = (time.time() - start) / n_runs
        
        # Benchmark PyTorch backward
        start = time.time()
        for _ in range(n_runs):
            v = value.clone().requires_grad_(True)
            out = reference_deformable_sampling(
                v, sampling_locations, attention_weights, valid_mask
            )
            out.sum().backward()
        torch.cuda.synchronize()
        pytorch_time = (time.time() - start) / n_runs
        
        return {
            'cuda_time_ms': cuda_time * 1000,
            'pytorch_time_ms': pytorch_time * 1000,
            'speedup': pytorch_time / cuda_time,
        }
    
    def test_forward_performance_standard(self, standard_config, device):
        """Test forward pass performance on standard config"""
        results = self.benchmark_forward(standard_config, device, n_runs=100)
        
        print("\n" + "="*60)
        print("FORWARD PASS PERFORMANCE (Standard Config)")
        print("="*60)
        print(f"CUDA time:    {results['cuda_time_ms']:.3f} ms")
        print(f"PyTorch time: {results['pytorch_time_ms']:.3f} ms")
        print(f"Speedup:      {results['speedup']:.2f}x")
        print("="*60)
        
        # Assert CUDA is faster
        assert results['speedup'] > 1.0, \
            f"CUDA should be faster than PyTorch (got {results['speedup']:.2f}x)"
    
    def test_forward_performance_large(self, large_config, device):
        """Test forward pass performance on large config"""
        results = self.benchmark_forward(large_config, device, n_runs=50)
        
        print("\n" + "="*60)
        print("FORWARD PASS PERFORMANCE (Large Config)")
        print("="*60)
        print(f"CUDA time:    {results['cuda_time_ms']:.3f} ms")
        print(f"PyTorch time: {results['pytorch_time_ms']:.3f} ms")
        print(f"Speedup:      {results['speedup']:.2f}x")
        print("="*60)
        
        assert results['speedup'] > 1.0, \
            f"CUDA should be faster than PyTorch (got {results['speedup']:.2f}x)"
    
    def test_backward_performance_standard(self, standard_config, device):
        """Test backward pass performance on standard config"""
        results = self.benchmark_backward(standard_config, device, n_runs=50)
        
        print("\n" + "="*60)
        print("BACKWARD PASS PERFORMANCE (Standard Config)")
        print("="*60)
        print(f"CUDA time:    {results['cuda_time_ms']:.3f} ms")
        print(f"PyTorch time: {results['pytorch_time_ms']:.3f} ms")
        print(f"Speedup:      {results['speedup']:.2f}x")
        print("="*60)
        
        assert results['speedup'] > 1.0, \
            f"CUDA backward should be faster (got {results['speedup']:.2f}x)"
    
    def test_end_to_end_performance(self, standard_config, device):
        """Test end-to-end (forward + backward) performance"""
        value, sampling_locations, attention_weights, valid_mask = \
            generate_test_data(standard_config, device)
        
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
        
        # Benchmark CUDA end-to-end
        start = time.time()
        for _ in range(n_runs):
            v = value.clone().requires_grad_(True)
            out = fused_deformable_sampling(
                v, sampling_locations, attention_weights, valid_mask,
                use_cuda_kernel=True
            )
            out.sum().backward()
        torch.cuda.synchronize()
        cuda_time = (time.time() - start) / n_runs
        
        # Benchmark PyTorch end-to-end
        start = time.time()
        for _ in range(n_runs):
            v = value.clone().requires_grad_(True)
            out = reference_deformable_sampling(
                v, sampling_locations, attention_weights, valid_mask
            )
            out.sum().backward()
        torch.cuda.synchronize()
        pytorch_time = (time.time() - start) / n_runs
        
        speedup = pytorch_time / cuda_time
        
        print("\n" + "="*60)
        print("END-TO-END PERFORMANCE (Forward + Backward)")
        print("="*60)
        print(f"CUDA time:    {cuda_time*1000:.3f} ms")
        print(f"PyTorch time: {pytorch_time*1000:.3f} ms")
        print(f"Speedup:      {speedup:.2f}x")
        print("="*60)
        
        assert speedup > 1.0, f"CUDA should be faster overall (got {speedup:.2f}x)"


# ==================== Pillar Projection Tests ====================

@pytest.mark.skipif(not PILLAR_PROJECTION_AVAILABLE, reason="Pillar projection not available")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestPillarProjectionCorrectness:
    """Test correctness of pillar projection CUDA implementation"""
    
    def test_pillar_projection_forward(self, device):
        """Test pillar projection forward pass"""
        # NOTE: Using fixed test parameters (not from model config)
        B, N_query, N_cam = 2, 50, 6
        N_ref = 4
        H_img, W_img = 900, 1600
        
        # Generate test data
        bev_coords = torch.randn(B, N_query, 2, device=device) * 50  # Scale to meters
        camera_intrinsics = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).expand(B, N_cam, -1, -1).clone()
        camera_intrinsics[:, :, 0, 0] = 1000  # fx
        camera_intrinsics[:, :, 1, 1] = 1000  # fy
        camera_intrinsics[:, :, 0, 2] = W_img / 2  # cx
        camera_intrinsics[:, :, 1, 2] = H_img / 2  # cy
        
        camera_extrinsics = torch.eye(4, device=device).unsqueeze(0).unsqueeze(0).expand(B, N_cam, -1, -1).clone()
        # Test with fixed heights (trained models may use different values)
        ref_heights = torch.tensor([0.0, 1.0, 2.0, 3.0], device=device)
        
        # CUDA forward
        reference_points = fused_pillar_projection(
            bev_coords, camera_intrinsics, camera_extrinsics,
            ref_heights, H_img, W_img,
            use_cuda_kernel=True
        )
        
        # Check shape
        assert reference_points.shape == (B, N_query, N_cam, N_ref, 2), \
            f"Shape mismatch: {reference_points.shape}"
        
        # Check values are in valid range [0, 1] or marked invalid
        assert reference_points.min() >= -0.1, "Reference points too small"
        assert reference_points.max() <= 1.1, "Reference points too large"
        
        print(f"\nPillar projection test passed")
        print(f"  Output shape: {reference_points.shape}")
        print(f"  Value range: [{reference_points.min():.3f}, {reference_points.max():.3f}]")


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "-s"])

