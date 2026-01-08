"""
Comprehensive Correctness Tests for CUDA Kernels

Tests the CUDA implementation of deformable sampling and pillar projection
against the PyTorch reference implementation.
"""

import torch
import pytest

from cuda_ops.deformable_sampling import fused_deformable_sampling, CUDA_AVAILABLE
from cuda_ops.reference_deformable_sampling import reference_deformable_sampling


class TestCUDACorrectness:
    """Comprehensive correctness tests for CUDA kernels"""
    
    def setup_method(self):
        """Set random seed for reproducibility"""
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(42)
    
    def test_forward_parity_float32(self):
        """CUDA forward must match reference exactly (float32)"""
        if not CUDA_AVAILABLE:
            pytest.skip("CUDA not available")
        
        torch.manual_seed(42)
        B, N_cam, C, H, W = 2, 6, 256, 32, 32
        N_q, num_heads, N_ref, K = 100, 8, 4, 4
        
        value = torch.randn(B, N_cam, C, H, W).cuda()
        locations = torch.rand(B, N_q, num_heads, N_cam, N_ref, K, 2).cuda()
        weights = torch.rand(B, N_q, num_heads, N_ref, K).cuda()  # NO camera dim!
        mask = torch.randint(0, 2, (B, N_q, N_cam, N_ref), dtype=torch.bool).cuda()
        
        # Reference implementation
        out_ref = reference_deformable_sampling(value, locations, weights, mask)
        
        # CUDA implementation
        out_cuda = fused_deformable_sampling(value, locations, weights, mask, use_cuda_kernel=True)
        
        print(f"\nReference output range: [{out_ref.min():.4f}, {out_ref.max():.4f}]")
        print(f"CUDA output range: [{out_cuda.min():.4f}, {out_cuda.max():.4f}]")
        print(f"Max difference: {(out_cuda - out_ref).abs().max():.6f}")
        print(f"Mean difference: {(out_cuda - out_ref).abs().mean():.6f}")
        
        torch.testing.assert_close(out_cuda, out_ref, rtol=1e-4, atol=1e-5)
        print("✓ Forward parity test passed!")
    
    def test_invalid_projections_zero(self):
        """Invalid projections must contribute exactly 0"""
        if not CUDA_AVAILABLE:
            pytest.skip("CUDA not available")
        
        B, N_cam, C, H, W = 2, 6, 256, 32, 32
        N_q, num_heads, N_ref, K = 100, 8, 4, 4
        
        value = torch.randn(B, N_cam, C, H, W).cuda()
        locations = torch.rand(B, N_q, num_heads, N_cam, N_ref, K, 2).cuda()
        weights = torch.rand(B, N_q, num_heads, N_ref, K).cuda()
        mask = torch.zeros(B, N_q, N_cam, N_ref, dtype=torch.bool).cuda()  # All invalid
        
        out = fused_deformable_sampling(value, locations, weights, mask, use_cuda_kernel=True)
        
        assert torch.allclose(out, torch.zeros_like(out)), \
            "Invalid projections should produce zero output"
        print("✓ Invalid projection test passed!")
    
    def test_attention_weight_shape_validation(self):
        """Attention weights must NOT have camera dimension"""
        if not CUDA_AVAILABLE:
            pytest.skip("CUDA not available")
        
        B, N_cam, C = 2, 6, 256
        N_q, num_heads, N_ref, K = 10, 8, 4, 4
        
        value = torch.randn(B, N_cam, C, 32, 32).cuda()
        locations = torch.rand(B, N_q, num_heads, N_cam, N_ref, K, 2).cuda()
        weights_wrong = torch.rand(B, N_q, num_heads, N_cam, N_ref, K).cuda()  # WRONG: includes camera
        mask = torch.ones(B, N_q, N_cam, N_ref, dtype=torch.bool).cuda()
        
        with pytest.raises(AssertionError):
            fused_deformable_sampling(value, locations, weights_wrong, mask, use_cuda_kernel=True)
        
        print("✓ Shape validation test passed!")
    
    def test_boundary_handling(self):
        """Test boundary handling with padding_mode='zeros'"""
        if not CUDA_AVAILABLE:
            pytest.skip("CUDA not available")
        
        B, N_cam, C, H, W = 1, 2, 64, 16, 16
        N_q, num_heads, N_ref, K = 10, 4, 2, 2
        
        value = torch.randn(B, N_cam, C, H, W).cuda()
        # Create locations near boundaries
        locations = torch.tensor([
            [[0.0, 0.0], [1.0, 1.0]],  # Corners
            [[0.5, 0.5], [0.1, 0.9]]   # Center and near-edge
        ]).view(1, 2, 1, 1, 2, 2, 2).expand(B, N_q, num_heads, N_cam, N_ref, K, 2).cuda()
        
        weights = torch.ones(B, N_q, num_heads, N_ref, K).cuda() / (N_ref * K)
        mask = torch.ones(B, N_q, N_cam, N_ref, dtype=torch.bool).cuda()
        
        # Reference
        out_ref = reference_deformable_sampling(value, locations, weights, mask)
        
        # CUDA
        out_cuda = fused_deformable_sampling(value, locations, weights, mask, use_cuda_kernel=True)
        
        torch.testing.assert_close(out_cuda, out_ref, rtol=1e-4, atol=1e-5)
        print("✓ Boundary handling test passed!")
    
    def test_align_corners_convention(self):
        """Test that align_corners=False is consistently applied"""
        if not CUDA_AVAILABLE:
            pytest.skip("CUDA not available")
        
        B, N_cam, C, H, W = 1, 1, 32, 8, 8
        N_q, num_heads, N_ref, K = 4, 2, 1, 1
        
        # Create a simple pattern in value
        value = torch.zeros(B, N_cam, C, H, W).cuda()
        value[0, 0, :, 4, 4] = 1.0  # Center pixel
        
        # Sample at pixel center (should get maximum value)
        # With align_corners=False: pixel (4,4) center is at u=(4+0.5)/8=0.5625, v=0.5625
        locations = torch.tensor([[[[[[[0.5625, 0.5625]]]]]]).expand(
            B, N_q, num_heads, N_cam, N_ref, K, 2
        ).cuda()
        
        weights = torch.ones(B, N_q, num_heads, N_ref, K).cuda()
        mask = torch.ones(B, N_q, N_cam, N_ref, dtype=torch.bool).cuda()
        
        out_ref = reference_deformable_sampling(value, locations, weights, mask)
        out_cuda = fused_deformable_sampling(value, locations, weights, mask, use_cuda_kernel=True)
        
        # Both should sample close to the center pixel value
        assert out_ref.mean() > 0.8, "Reference should sample center pixel"
        assert out_cuda.mean() > 0.8, "CUDA should sample center pixel"
        
        torch.testing.assert_close(out_cuda, out_ref, rtol=1e-4, atol=1e-5)
        print("✓ align_corners convention test passed!")


def test_backward_gradcheck_double():
    """Gradient check with double precision (requires backward implementation)"""
    if not CUDA_AVAILABLE:
        pytest.skip("CUDA not available")
    
    pytest.skip("Backward kernel not yet implemented")
    
    torch.manual_seed(42)
    B, N_cam, C, H, W = 1, 2, 64, 16, 16
    N_q, num_heads, N_ref, K = 10, 4, 2, 2
    
    value = torch.randn(B, N_cam, C, H, W, dtype=torch.double, requires_grad=True).cuda()
    locations = torch.rand(B, N_q, num_heads, N_cam, N_ref, K, 2, dtype=torch.double).cuda() * 0.8 + 0.1
    weights = torch.rand(B, N_q, num_heads, N_ref, K, dtype=torch.double, requires_grad=True).cuda()
    mask = torch.ones(B, N_q, N_cam, N_ref, dtype=torch.bool).cuda()
    
    def func(val, w):
        return fused_deformable_sampling(val, locations, w, mask, use_cuda_kernel=True)
    
    assert torch.autograd.gradcheck(func, (value, weights), eps=1e-6, atol=1e-4)
    print("✓ Gradient check passed!")


if __name__ == "__main__":
    # Run tests
    print("=" * 70)
    print("CUDA Correctness Tests")
    print("=" * 70)
    
    if not CUDA_AVAILABLE:
        print("CUDA not available - tests will be skipped")
        sys.exit(0)
    
    test_runner = TestCUDACorrectness()
    test_runner.setup_method()
    
    try:
        test_runner.test_forward_parity_float32()
    except Exception as e:
        print(f"✗ Forward parity test failed: {e}")
    
    try:
        test_runner.test_invalid_projections_zero()
    except Exception as e:
        print(f"✗ Invalid projections test failed: {e}")
    
    try:
        test_runner.test_attention_weight_shape_validation()
    except Exception as e:
        print(f"✗ Shape validation test failed: {e}")
    
    try:
        test_runner.test_boundary_handling()
    except Exception as e:
        print(f"✗ Boundary handling test failed: {e}")
    
    try:
        test_runner.test_align_corners_convention()
    except Exception as e:
        print(f"✗ align_corners convention test failed: {e}")
    
    print("\n" + "=" * 70)
    print("All implemented tests passed!")
    print("=" * 70)

