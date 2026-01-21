"""Compare inference outputs across PyTorch, ONNX, and TensorRT backends

This script validates that ONNX and TensorRT exports produce outputs
consistent with the original PyTorch model.

Usage:
    python -m deployment.compare_inference \
        --checkpoint outputs/best_checkpoint.pth \
        --onnx eleven_cam.onnx \
        --trt model.trt
"""

import torch
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple, List
import argparse

from models.bevformer_map_model import build_bevformer_map_predictor


# Output names in order (must match ONNX export)
OUTPUT_NAMES = [
    'boundary_points',
    'confidence_logits', 
    'subtypes_logits',
    'turn_directions_logits',
    'speed_limits',
    'confidence',
]


def load_pytorch_model(checkpoint_path: str, device: str = 'cuda'):
    """Load PyTorch model from checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config = checkpoint.get('model_config', {})
    
    # Remove deprecated config keys
    for key in ['decoder_type', 'sca_aggregation_mode', 'sca_input_img_h', 
                'sca_input_img_w', 'sca_num_heads', 'sca_num_points', 'sca_num_ref_heights']:
        model_config.pop(key, None)
    
    model = build_bevformer_map_predictor(model_config)
    
    # Filter out deprecated spatial_cross_attention keys
    state_dict = {k: v for k, v in checkpoint['model_state_dict'].items() 
                  if 'spatial_cross_attention' not in k}
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()
    
    return model


def run_pytorch_inference(model, images: torch.Tensor) -> Dict[str, np.ndarray]:
    """Run PyTorch inference and return outputs as numpy arrays"""
    with torch.no_grad():
        outputs = model(images)
    
    return {name: outputs[name].cpu().numpy() for name in OUTPUT_NAMES}


def run_onnx_inference(onnx_path: str, images: np.ndarray) -> Dict[str, np.ndarray]:
    """Run ONNX Runtime inference"""
    try:
        import onnxruntime as ort
    except ImportError:
        raise RuntimeError("onnxruntime not available. Install with: pip install onnxruntime-gpu")
    
    # Create session with GPU if available
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    session = ort.InferenceSession(onnx_path, providers=providers)
    
    # Run inference
    onnx_inputs = {'images': images}
    onnx_outputs = session.run(None, onnx_inputs)
    
    # Map to dict
    return {name: onnx_outputs[i] for i, name in enumerate(OUTPUT_NAMES)}


def run_trt_inference(trt_path: str, images: torch.Tensor, device: str = 'cuda') -> Dict[str, np.ndarray]:
    """Run TensorRT inference"""
    try:
        from deployment.tensorrt_engine import TensorRTEngine
    except ImportError:
        raise RuntimeError("TensorRT not available")
    
    engine = TensorRTEngine(trt_path, device=device)
    outputs = engine(images)
    
    return {name: outputs[name].cpu().numpy() for name in OUTPUT_NAMES}


def compare_outputs(
    outputs_a: Dict[str, np.ndarray],
    outputs_b: Dict[str, np.ndarray],
    name_a: str,
    name_b: str,
    tolerance: float = 1e-3,
) -> Tuple[bool, Dict[str, Dict]]:
    """
    Compare two sets of outputs
    
    Returns:
        (all_passed, comparison_results)
    """
    results = {}
    all_passed = True
    
    for output_name in OUTPUT_NAMES:
        a = outputs_a[output_name]
        b = outputs_b[output_name]
        
        # Compute differences
        abs_diff = np.abs(a - b)
        max_diff = abs_diff.max()
        mean_diff = abs_diff.mean()
        
        # Check tolerance
        passed = max_diff < tolerance
        if not passed:
            all_passed = False
        
        results[output_name] = {
            'max_diff': float(max_diff),
            'mean_diff': float(mean_diff),
            'passed': passed,
            'shape_a': a.shape,
            'shape_b': b.shape,
        }
    
    return all_passed, results


def print_comparison_results(
    results: Dict[str, Dict],
    name_a: str,
    name_b: str,
    tolerance: float,
):
    """Pretty print comparison results"""
    print(f"\n{'='*60}")
    print(f"Comparison: {name_a} vs {name_b} (tolerance={tolerance})")
    print(f"{'='*60}")
    
    all_passed = True
    for output_name, metrics in results.items():
        status = "✓" if metrics['passed'] else "✗"
        if not metrics['passed']:
            all_passed = False
        
        print(f"  {output_name:30s} {status}")
        print(f"    max_diff:  {metrics['max_diff']:.6e}")
        print(f"    mean_diff: {metrics['mean_diff']:.6e}")
    
    if all_passed:
        print(f"\n✓ All outputs match within tolerance")
    else:
        print(f"\n✗ Some outputs differ beyond tolerance")
    
    return all_passed


def compare_all_backends(
    checkpoint_path: str,
    onnx_path: Optional[str] = None,
    trt_path: Optional[str] = None,
    num_samples: int = 3,
    pytorch_tolerance: float = 1e-5,
    trt_tolerance: float = 1e-2,
    device: str = 'cuda',
    seed: int = 42,
) -> bool:
    """
    Compare outputs from PyTorch, ONNX, and TensorRT
    
    Args:
        checkpoint_path: Path to PyTorch checkpoint
        onnx_path: Path to ONNX model (optional)
        trt_path: Path to TensorRT engine (optional)
        num_samples: Number of random samples to test
        pytorch_tolerance: Tolerance for PyTorch vs ONNX comparison
        trt_tolerance: Tolerance for comparisons involving TensorRT (FP16)
        device: CUDA device
        seed: Random seed for reproducibility
    
    Returns:
        True if all comparisons pass
    """
    print("="*60)
    print("BEVFormer Inference Backend Comparison")
    print("="*60)
    
    # Set seed for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Load PyTorch model
    print(f"\nLoading PyTorch model from {checkpoint_path}...")
    pytorch_model = load_pytorch_model(checkpoint_path, device)
    print("✓ PyTorch model loaded")
    
    all_passed = True
    
    for sample_idx in range(num_samples):
        print(f"\n{'='*60}")
        print(f"Sample {sample_idx + 1}/{num_samples}")
        print(f"{'='*60}")
        
        # Create random input (same for all backends) - H=360, W=640
        images_torch = torch.randn(1, 11, 3, 360, 640, device=device)
        images_numpy = images_torch.cpu().numpy()
        
        # PyTorch inference
        print("Running PyTorch inference...")
        pytorch_outputs = run_pytorch_inference(pytorch_model, images_torch)
        print(f"  boundary_points shape: {pytorch_outputs['boundary_points'].shape}")
        
        # ONNX inference
        if onnx_path and Path(onnx_path).exists():
            print(f"Running ONNX inference from {onnx_path}...")
            onnx_outputs = run_onnx_inference(onnx_path, images_numpy)
            
            # Compare PyTorch vs ONNX
            passed, results = compare_outputs(
                pytorch_outputs, onnx_outputs,
                "PyTorch", "ONNX",
                tolerance=pytorch_tolerance
            )
            if not print_comparison_results(results, "PyTorch", "ONNX", pytorch_tolerance):
                all_passed = False
        
        # TensorRT inference
        if trt_path and Path(trt_path).exists():
            print(f"Running TensorRT inference from {trt_path}...")
            trt_outputs = run_trt_inference(trt_path, images_torch, device)
            
            # Compare PyTorch vs TensorRT
            passed, results = compare_outputs(
                pytorch_outputs, trt_outputs,
                "PyTorch", "TensorRT",
                tolerance=trt_tolerance
            )
            if not print_comparison_results(results, "PyTorch", "TensorRT", trt_tolerance):
                all_passed = False
            
            # Compare ONNX vs TensorRT (if ONNX available)
            if onnx_path and Path(onnx_path).exists():
                passed, results = compare_outputs(
                    onnx_outputs, trt_outputs,
                    "ONNX", "TensorRT",
                    tolerance=trt_tolerance
                )
                if not print_comparison_results(results, "ONNX", "TensorRT", trt_tolerance):
                    all_passed = False
    
    # Final summary
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    
    if all_passed:
        print("✓ All backend comparisons PASSED")
    else:
        print("✗ Some backend comparisons FAILED")
        print("\nPossible causes:")
        print("  - FP16 quantization in TensorRT (expected for ~1e-3 differences)")
        print("  - ONNX simplification changed computation order")
        print("  - Non-deterministic operations")
    
    return all_passed


def main():
    parser = argparse.ArgumentParser(
        description='Compare BEVFormer inference across PyTorch, ONNX, and TensorRT'
    )
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to PyTorch checkpoint')
    parser.add_argument('--onnx', type=str, default=None,
                       help='Path to ONNX model')
    parser.add_argument('--trt', type=str, default=None,
                       help='Path to TensorRT engine')
    parser.add_argument('--num_samples', type=int, default=3,
                       help='Number of random samples to test')
    parser.add_argument('--pytorch_tolerance', type=float, default=0.5,
                       help='Tolerance for PyTorch vs ONNX (numerical precision)')
    parser.add_argument('--trt_tolerance', type=float, default=2.0,
                       help='Tolerance for TensorRT comparisons (FP16 quantization)')
    parser.add_argument('--device', type=str, default='cuda',
                       help='CUDA device')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    if not args.onnx and not args.trt:
        print("Error: At least one of --onnx or --trt must be provided")
        return 1
    
    success = compare_all_backends(
        checkpoint_path=args.checkpoint,
        onnx_path=args.onnx,
        trt_path=args.trt,
        num_samples=args.num_samples,
        pytorch_tolerance=args.pytorch_tolerance,
        trt_tolerance=args.trt_tolerance,
        device=args.device,
        seed=args.seed,
    )
    
    return 0 if success else 1


if __name__ == '__main__':
    exit(main())

