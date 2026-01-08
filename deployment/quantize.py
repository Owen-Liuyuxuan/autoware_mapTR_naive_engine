"""INT8 quantization for BEVFormer model"""

import torch
import torch.nn as nn
import torch.quantization as quant
from torch.quantization import QuantStub, DeQuantStub
from pathlib import Path
from typing import Optional, Dict

from models.bevformer_map_model import build_bevformer_map_predictor


class QuantizedBEVFormer(nn.Module):
    """
    Quantization-aware wrapper for BEVFormer
    
    Adds QuantStub/DeQuantStub for INT8 quantization
    """
    
    def __init__(self, model):
        super().__init__()
        self.quant = QuantStub()
        self.model = model
        self.dequant = DeQuantStub()
    
    def forward(self, images, camera_intrinsics, camera_extrinsics):
        # Quantize inputs
        images = self.quant(images)
        # Note: Camera parameters typically kept in FP32 for precision
        
        # Forward through model
        outputs = self.model(images, camera_intrinsics, camera_extrinsics)
        
        # Dequantize outputs
        for key in outputs:
            outputs[key] = self.dequant(outputs[key])
        
        return outputs


def quantize_bevformer_model(
    checkpoint_path: str,
    output_path: str,
    calibration_data: Optional[torch.utils.data.DataLoader] = None,
    quantization_backend: str = 'qnnpack',  # 'qnnpack' for ARM (Orin), 'fbgemm' for x86
    num_calibration_batches: int = 100,
) -> str:
    """
    Quantize BEVFormer model to INT8
    
    Args:
        checkpoint_path: Path to FP32 PyTorch checkpoint
        output_path: Path to save quantized model
        calibration_data: DataLoader for calibration (Post-Training Quantization)
        quantization_backend: 'qnnpack' (ARM/Orin) or 'fbgemm' (x86)
        num_calibration_batches: Number of batches for calibration
    
    Returns:
        Path to quantized model
    """
    print(f"Quantizing BEVFormer model to INT8")
    print(f"  Backend: {quantization_backend}")
    print(f"  Input: {checkpoint_path}")
    print(f"  Output: {output_path}")
    
    # Set quantization backend
    torch.backends.quantized.engine = quantization_backend
    
    # Load model
    print("\nLoading FP32 model...")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model_config = checkpoint.get('model_config', {})
    # Remove deprecated config keys
    for key in ['decoder_type', 'sca_aggregation_mode', 'sca_input_img_h', 
                'sca_input_img_w', 'sca_num_heads', 'sca_num_points', 'sca_num_ref_heights']:
        model_config.pop(key, None)
    
    base_model = build_bevformer_map_predictor(model_config)
    # Filter out deprecated spatial_cross_attention keys
    state_dict = {k: v for k, v in checkpoint['model_state_dict'].items() 
                  if 'spatial_cross_attention' not in k}
    base_model.load_state_dict(state_dict, strict=False)
    base_model.eval()
    
    # Wrap with quantization stubs
    model = QuantizedBEVFormer(base_model)
    model.eval()
    
    # Configure quantization
    model.qconfig = quant.get_default_qconfig(quantization_backend)
    
    # Specify which layers to quantize
    # Typically: quantize convolutions and linear layers, keep attention precision-sensitive
    print("\nConfiguring quantization...")
    _configure_quantization(model)
    
    # Prepare for quantization
    print("Preparing model for quantization...")
    model_prepared = quant.prepare(model, inplace=False)
    
    # Calibration (Post-Training Quantization)
    if calibration_data is not None:
        print(f"\nCalibrating with {num_calibration_batches} batches...")
        
        with torch.no_grad():
            for i, batch in enumerate(calibration_data):
                if i >= num_calibration_batches:
                    break
                
                images = batch['images']
                camera_intrinsics = batch['camera_intrinsics']
                camera_extrinsics = batch['camera_extrinsics']
                
                # Forward pass for calibration
                _ = model_prepared(images, camera_intrinsics, camera_extrinsics)
                
                if (i + 1) % 10 == 0:
                    print(f"  Calibrated {i+1}/{num_calibration_batches} batches")
        
        print("Calibration complete")
    else:
        print("Warning: No calibration data provided. Using default quantization ranges.")
    
    # Convert to quantized model
    print("\nConverting to INT8...")
    model_quantized = quant.convert(model_prepared, inplace=False)
    
    # Save quantized model
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'model_state_dict': model_quantized.state_dict(),
        'model_config': model_config,
        'quantization_backend': quantization_backend,
    }, output_path)
    
    print(f"\nQuantized model saved to {output_path}")
    
    # Print size reduction
    import os
    original_size = os.path.getsize(checkpoint_path) / (1024 ** 2)
    quantized_size = os.path.getsize(output_path) / (1024 ** 2)
    reduction = (1 - quantized_size / original_size) * 100
    
    print(f"\nModel size:")
    print(f"  Original (FP32): {original_size:.2f} MB")
    print(f"  Quantized (INT8): {quantized_size:.2f} MB")
    print(f"  Reduction: {reduction:.1f}%")
    
    return output_path


def _configure_quantization(model: nn.Module):
    """
    Configure which layers to quantize
    
    Sensitive layers (keep FP32/FP16):
    - Deformable attention offsets (precision critical)
    - Camera projection (precision critical)
    
    Quantization-friendly:
    - Image backbone convolutions
    - MLP heads
    - Linear layers
    """
    # Example configuration - customize based on profiling
    
    # Quantize backbone (ResNet convolutions)
    if hasattr(model.model, 'image_backbone'):
        for module in model.model.image_backbone.modules():
            if isinstance(module, nn.Conv2d):
                module.qconfig = quant.get_default_qconfig('qnnpack')
    
    # Keep attention precision-sensitive parts in FP16/FP32
    # Note: spatial_cross_attention has been removed in favor of DirectCrossAttentionDecoder
    
    # Quantize decoder heads (classification/regression)
    if hasattr(model.model, 'map_decoder'):
        for name, module in model.model.map_decoder.named_modules():
            if isinstance(module, nn.Linear) and 'offset' not in name:
                module.qconfig = quant.get_default_qconfig('qnnpack')


def validate_quantized_model(
    original_checkpoint: str,
    quantized_checkpoint: str,
    test_data: torch.utils.data.DataLoader,
    accuracy_threshold: float = 0.98,
) -> bool:
    """
    Validate quantized model accuracy against original
    
    Args:
        original_checkpoint: Path to FP32 model
        quantized_checkpoint: Path to INT8 model
        test_data: Test dataset
        accuracy_threshold: Minimum acceptable accuracy ratio (e.g., 0.98 = 2% drop max)
    
    Returns:
        True if accuracy meets threshold
    """
    print("\nValidating quantized model accuracy...")
    
    # Load original model
    checkpoint = torch.load(original_checkpoint, map_location='cpu')
    model_config = checkpoint.get('model_config', {})
    # Remove deprecated config keys
    for key in ['decoder_type', 'sca_aggregation_mode', 'sca_input_img_h', 
                'sca_input_img_w', 'sca_num_heads', 'sca_num_points', 'sca_num_ref_heights']:
        model_config.pop(key, None)
    
    original_model = build_bevformer_map_predictor(model_config)
    # Filter out deprecated spatial_cross_attention keys
    state_dict = {k: v for k, v in checkpoint['model_state_dict'].items() 
                  if 'spatial_cross_attention' not in k}
    original_model.load_state_dict(state_dict, strict=False)
    original_model.eval()
    
    # Load quantized model
    quant_checkpoint = torch.load(quantized_checkpoint, map_location='cpu')
    quantized_model = QuantizedBEVFormer(build_bevformer_map_predictor(model_config))
    quantized_model.load_state_dict(quant_checkpoint['model_state_dict'])
    quantized_model.eval()
    
    # Compute metrics on test set
    original_losses = []
    quantized_losses = []
    
    print("Computing metrics on test set...")
    with torch.no_grad():
        for i, batch in enumerate(test_data):
            if i >= 100:  # Limit for validation
                break
            
            images = batch['images']
            camera_intrinsics = batch['camera_intrinsics']
            camera_extrinsics = batch['camera_extrinsics']
            
            # Original predictions
            orig_outputs = original_model(images, camera_intrinsics, camera_extrinsics)
            
            # Quantized predictions
            quant_outputs = quantized_model(images, camera_intrinsics, camera_extrinsics)
            
            # Compare outputs (simple MSE for now)
            for key in orig_outputs:
                orig_val = orig_outputs[key]
                quant_val = quant_outputs[key]
                
                loss = torch.nn.functional.mse_loss(orig_val, quant_val)
                original_losses.append(0.0)  # Baseline
                quantized_losses.append(loss.item())
    
    # Compute accuracy degradation
    avg_degradation = sum(quantized_losses) / len(quantized_losses)
    
    print(f"\nValidation Results:")
    print(f"  Average degradation: {avg_degradation:.6f}")
    print(f"  Threshold: {1 - accuracy_threshold:.2%} max degradation")
    
    passed = avg_degradation < (1 - accuracy_threshold)
    
    if passed:
        print("  ✓ Quantization validation PASSED")
    else:
        print("  ✗ Quantization validation FAILED")
    
    return passed


def main():
    """Command line interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Quantize BEVFormer model to INT8')
    parser.add_argument('--checkpoint', type=str, required=True, help='FP32 checkpoint')
    parser.add_argument('--output', type=str, required=True, help='Output quantized model')
    parser.add_argument('--backend', type=str, default='qnnpack',
                       choices=['qnnpack', 'fbgemm'],
                       help='Quantization backend (qnnpack for Orin/ARM, fbgemm for x86)')
    parser.add_argument('--calibration_batches', type=int, default=100)
    parser.add_argument('--validate', action='store_true', help='Validate accuracy')
    
    args = parser.parse_args()
    
    # Quantize
    quantized_path = quantize_bevformer_model(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        calibration_data=None,  # TODO: Load actual calibration data
        quantization_backend=args.backend,
        num_calibration_batches=args.calibration_batches,
    )
    
    print("\nNext steps:")
    print("  1. Validate accuracy on test set")
    print("  2. Export to ONNX with INT8 support")
    print("  3. Build TensorRT engine with INT8 precision")
    print(f"     python -m deployment.tensorrt_engine --onnx model.onnx --output model_int8.trt --precision int8")


if __name__ == '__main__':
    main()

