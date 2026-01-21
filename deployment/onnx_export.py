"""Export BEVFormer model to ONNX format"""

import torch
import torch.onnx
from pathlib import Path
from typing import Dict, Tuple, Optional

from models.bevformer_map_model import build_bevformer_map_predictor


def export_bevformer_to_onnx(
    model_checkpoint: str,
    output_path: str,
    input_shapes: Optional[Dict[str, Tuple]] = None,
    opset_version: int = 13,
    simplify: bool = True,
) -> str:
    """
    Export BEVFormer model to ONNX format
    
    Args:
        model_checkpoint: Path to PyTorch checkpoint
        output_path: Path to save ONNX model
        input_shapes: Input tensor shapes (defaults to automotive config)
        opset_version: ONNX opset version
        simplify: Whether to simplify ONNX graph
    
    Returns:
        Path to exported ONNX model
    """
    print(f"Exporting BEVFormer to ONNX: {output_path}")
    
    # Default input shapes for automotive (batch=1, 6 cameras, 640x360 images)
    if input_shapes is None:
        input_shapes = {
            'batch_size': 1,
            'num_cameras': 11,
            'image_height': 360,
            'image_width': 640,
        }
    
    B = input_shapes['batch_size']
    N_cam = input_shapes['num_cameras']
    H = input_shapes['image_height']
    W = input_shapes['image_width']
    
    # Load model
    print("Loading model...")
    checkpoint = torch.load(model_checkpoint, map_location='cpu')
    
    # Get model config from checkpoint
    if 'model_config' in checkpoint:
        model_config = checkpoint['model_config']
        # Remove deprecated config keys
        for key in ['decoder_type', 'sca_aggregation_mode', 'sca_input_img_h', 
                    'sca_input_img_w', 'sca_num_heads', 'sca_num_points', 'sca_num_ref_heights']:
            model_config.pop(key, None)
        print("Loaded model config from checkpoint")
    else:
        print("Warning: No model config in checkpoint, using defaults")
        model_config = {}
    
    # Build model
    model = build_bevformer_map_predictor(model_config)
    # Filter out deprecated spatial_cross_attention keys
    state_dict = {k: v for k, v in checkpoint['model_state_dict'].items() 
                  if 'spatial_cross_attention' not in k}
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    
    print(f"Model loaded: {sum(p.numel() for p in model.parameters())} parameters")
    
    # Create dummy inputs
    dummy_images = torch.randn(B, N_cam, 3, H, W)
    # dummy_intrinsics = torch.randn(B, N_cam, 3, 3)
    # dummy_extrinsics = torch.randn(B, N_cam, 4, 4)
    
    # Input names
    input_names = ['images'] #, 'camera_intrinsics', 'camera_extrinsics']
    
    # Output names (must match model forward pass output dict keys exactly)
    output_names = [
        'boundary_points',
        'confidence_logits',
        'subtypes_logits',
        'turn_directions_logits',
        'speed_limits',
        'confidence',
    ]
    
    # Dynamic axes (optional - for automotive we use fixed shapes)
    dynamic_axes = {
        # 'images': {0: 'batch'},  # Uncomment for dynamic batch size
        # 'camera_intrinsics': {0: 'batch'},
        # 'camera_extrinsics': {0: 'batch'},
    }
    
    # Export
    print("Exporting to ONNX...")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_images), #, dummy_intrinsics, dummy_extrinsics),
            output_path,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset_version,
            do_constant_folding=True,
            verbose=False,
        )
    
    print(f"ONNX model exported to {output_path}")
    
    # Verify ONNX model
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX model verification passed")
        
        # Simplify ONNX graph
        if simplify:
            try:
                from onnxsim import simplify
                print("Simplifying ONNX graph...")
                simplified_model, check = simplify(onnx_model)
                if check:
                    onnx.save(simplified_model, output_path)
                    print("ONNX graph simplified")
                else:
                    print("Warning: ONNX simplification failed validation")
            except ImportError:
                print("Warning: onnx-simplifier not available, skipping simplification")
    
    except ImportError:
        print("Warning: ONNX not available for verification")
    
    # Print model info
    print("\nModel Information:")
    print(f"  Input shapes:")
    print(f"    images: {dummy_images.shape}")
    #print(f"    camera_intrinsics: {dummy_intrinsics.shape}")
    #print(f"    camera_extrinsics: {dummy_extrinsics.shape}")
    print(f"  Opset version: {opset_version}")
    
    return output_path


def test_onnx_inference(
    onnx_path: str,
    pytorch_checkpoint: str,
    tolerance: float = 1e-4,
):
    """
    Test ONNX model inference against PyTorch
    
    Args:
        onnx_path: Path to ONNX model
        pytorch_checkpoint: Path to PyTorch checkpoint
        tolerance: Numerical tolerance for comparison
    """
    print("\nTesting ONNX inference...")
    
    try:
        import onnxruntime as ort
    except ImportError:
        print("Warning: onnxruntime not available, skipping test")
        return
    
    # Load PyTorch model
    checkpoint = torch.load(pytorch_checkpoint, map_location='cpu')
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
    model.eval()
    
    # Create test inputs (H=360, W=640)
    images = torch.randn(1, 11, 3, 360, 640)
    #intrinsics = torch.randn(1, 6, 3, 3)
    #extrinsics = torch.randn(1, 6, 4, 4)
    
    # PyTorch inference
    with torch.no_grad():
        pytorch_outputs = model(images)
    
    # ONNX inference
    ort_session = ort.InferenceSession(onnx_path)
    
    onnx_inputs = {
        'images': images.numpy(),
        #'camera_intrinsics': intrinsics.numpy(),
        #'camera_extrinsics': extrinsics.numpy(),
    }
    
    onnx_outputs = ort_session.run(None, onnx_inputs)
    
    # Compare outputs
    print("\nOutput comparison:")
    output_names = ['boundary_points', 'confidence_logits', 'subtypes_logits',
                   'turn_directions_logits', 'speed_limits', 'confidence']
    
    all_close = True
    for i, name in enumerate(output_names):
        pytorch_out = pytorch_outputs[name].numpy()
        onnx_out = onnx_outputs[i]
        
        max_diff = np.abs(pytorch_out - onnx_out).max()
        is_close = max_diff < tolerance
        
        print(f"  {name}: max_diff={max_diff:.6f} {'✓' if is_close else '✗'}")
        
        if not is_close:
            all_close = False
    
    if all_close:
        print("\n✓ All outputs match within tolerance")
    else:
        print("\n✗ Some outputs differ beyond tolerance")
    
    return all_close


def main():
    """Command line interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Export BEVFormer to ONNX')
    parser.add_argument('--checkpoint', type=str, required=True, help='PyTorch checkpoint')
    parser.add_argument('--output', type=str, required=True, help='Output ONNX path')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--opset', type=int, default=13)
    parser.add_argument('--simplify', action='store_true', help='Simplify ONNX graph')
    parser.add_argument('--test', action='store_true', help='Test ONNX inference')
    
    args = parser.parse_args()
    
    # Export (H=360, W=640)
    onnx_path = export_bevformer_to_onnx(
        model_checkpoint=args.checkpoint,
        output_path=args.output,
        input_shapes={'batch_size': args.batch_size, 'num_cameras': 11,
                     'image_height': 360, 'image_width': 640},
        opset_version=args.opset,
        simplify=args.simplify,
    )
    
    # Test
    if args.test:
        test_onnx_inference(onnx_path, args.checkpoint)
    
    print("\nNext steps:")
    print(f"  1. Build TensorRT engine:")
    print(f"     python -m deployment.tensorrt_engine --onnx {onnx_path} --output model.trt --precision fp16")
    print(f"  2. Run inference:")
    print(f"     from deployment import TensorRTEngine")
    print(f"     engine = TensorRTEngine('model.trt')")


if __name__ == '__main__':
    import numpy as np
    main()

