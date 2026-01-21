"""TensorRT engine builder for BEVFormer deployment"""

import torch
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Tuple, List
import json

try:
    import tensorrt as trt
    TRT_AVAILABLE = True
except ImportError:
    TRT_AVAILABLE = False
    print("Warning: TensorRT not available. Install with: pip install tensorrt")

# TensorRT logger
class TRTLogger(trt.ILogger):
    def __init__(self, min_severity=trt.Logger.WARNING):
        super().__init__()
        self.min_severity = min_severity
    
    def log(self, severity, msg):
        if severity <= self.min_severity:
            print(f"[TRT {severity}] {msg}")


class TensorRTEngine:
    """
    TensorRT inference engine for BEVFormer
    
    Optimizations:
    - FP16 precision for 2x speedup on Orin
    - Fixed input shapes for automotive use case
    - DLA usage on Orin for power efficiency
    - Deterministic execution for safety
    
    Compatible with TensorRT 10.x API.
    """
    
    def __init__(
        self,
        engine_path: str,
        device: str = 'cuda:0',
    ):
        """
        Args:
            engine_path: Path to serialized TensorRT engine (.trt file)
            device: CUDA device
        """
        if not TRT_AVAILABLE:
            raise RuntimeError("TensorRT is not available")
        
        self.device = torch.device(device)
        self.logger = TRTLogger()
        
        # Load engine
        print(f"Loading TensorRT engine from {engine_path}")
        with open(engine_path, 'rb') as f:
            engine_data = f.read()
        
        runtime = trt.Runtime(self.logger)
        self.engine = runtime.deserialize_cuda_engine(engine_data)
        
        if self.engine is None:
            raise RuntimeError(f"Failed to load TensorRT engine from {engine_path}")
        
        self.context = self.engine.create_execution_context()
        
        # Get input/output tensors (TensorRT 10.x API)
        self.tensor_names = []
        self.input_names = []
        self.output_names = []
        self.tensor_shapes = {}
        self.tensor_dtypes = {}
        
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            self.tensor_names.append(name)
            
            # Get tensor mode (INPUT or OUTPUT)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)
            
            # Store shape and dtype for each tensor
            self.tensor_shapes[name] = self.engine.get_tensor_shape(name)
            self.tensor_dtypes[name] = self.engine.get_tensor_dtype(name)
        
        print(f"Engine loaded successfully")
        print(f"  Inputs: {self.input_names}")
        print(f"  Outputs: {self.output_names}")
    
    def __call__(
        self,
        images: torch.Tensor,
        #camera_intrinsics: torch.Tensor,
       # camera_extrinsics: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Run inference
        
        Args:
            images: [B, N_cam, 3, H, W]
            camera_intrinsics: [B, N_cam, 3, 3]
            camera_extrinsics: [B, N_cam, 4, 4]
        
        Returns:
            Dictionary of predictions
        """
        return self.infer(images) #, camera_intrinsics, camera_extrinsics)
    
    def infer(
        self,
        images: torch.Tensor,
        #camera_intrinsics: torch.Tensor,
        #camera_extrinsics: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Run TensorRT inference (TensorRT 10.x API)"""
        
        # Prepare inputs - ensure they are on GPU and contiguous
        inputs = {
            'images': images.to(self.device).contiguous(),
            #'camera_intrinsics': camera_intrinsics.to(self.device).contiguous(),
            #'camera_extrinsics': camera_extrinsics.to(self.device).contiguous(),
        }
        
        # Allocate outputs
        outputs = {}
        for name in self.output_names:
            shape = tuple(self.tensor_shapes[name])
            dtype = trt.nptype(self.tensor_dtypes[name])
            
            outputs[name] = torch.empty(
                shape,
                dtype=torch.from_numpy(np.array([], dtype=dtype)).dtype,
                device=self.device
            )
        
        # Set tensor addresses (TensorRT 10.x API)
        for name in self.tensor_names:
            if name in inputs:
                self.context.set_tensor_address(name, inputs[name].data_ptr())
            elif name in outputs:
                self.context.set_tensor_address(name, outputs[name].data_ptr())
            else:
                raise ValueError(f"Unknown tensor: {name}")
        
        # Execute using execute_async_v3 (TensorRT 10.x preferred method)
        # Use default CUDA stream (0)
        success = self.context.execute_async_v3(0)
        
        if not success:
            raise RuntimeError("TensorRT inference failed")
        
        # Synchronize
        torch.cuda.synchronize()
        
        return outputs
    
    def warmup(self, num_iterations: int = 10):
        """Warmup the engine (TensorRT 10.x API)"""
        print(f"Warming up engine ({num_iterations} iterations)...")
        
        # Create dummy inputs based on tensor shapes
        dummy_inputs = {}
        for name in self.input_names:
            shape = tuple(self.tensor_shapes[name])
            dummy_inputs[name] = torch.randn(*shape, device=self.device)
        
        # Run warmup iterations (H=360, W=640)
        for _ in range(num_iterations):
            _ = self.infer(
                dummy_inputs.get('images', torch.randn(1, 11, 3, 360, 640, device=self.device)),
                #dummy_inputs.get('camera_intrinsics', torch.randn(1, 11, 3, 3, device=self.device)),
                #dummy_inputs.get('camera_extrinsics', torch.randn(1, 11, 4, 4, device=self.device)),
            )
        
        print("Warmup complete")


def build_bevformer_engine(
    onnx_path: str,
    engine_path: str,
    precision: str = 'fp16',
    max_batch_size: int = 1,
    workspace_size_gb: int = 4,
    use_dla: bool = False,
    dla_core: int = 0,
    strict_types: bool = True,
    input_shapes: Optional[Dict[str, Tuple]] = None,
) -> str:
    """
    Build TensorRT engine from ONNX model
    
    Args:
        onnx_path: Path to ONNX model
        engine_path: Path to save TensorRT engine
        precision: 'fp32', 'fp16', or 'int8'
        max_batch_size: Maximum batch size (1 for automotive)
        workspace_size_gb: GPU memory workspace in GB
        use_dla: Use Deep Learning Accelerator (Orin only)
        dla_core: DLA core index (0 or 1 on Orin)
        strict_types: Deterministic execution (required for safety)
        input_shapes: Fixed input shapes for optimization
    
    Returns:
        Path to built engine
    """
    if not TRT_AVAILABLE:
        raise RuntimeError("TensorRT not available")
    
    print(f"Building TensorRT engine from {onnx_path}")
    print(f"  Precision: {precision}")
    print(f"  Max batch size: {max_batch_size}")
    print(f"  Use DLA: {use_dla}")
    
    # Create builder
    logger = TRTLogger(min_severity=trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX
    print("Parsing ONNX model...")
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            raise RuntimeError("Failed to parse ONNX model")
    
    print(f"Network parsed: {network.num_inputs} inputs, {network.num_outputs} outputs")
    
    # Configure builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_size_gb << 30)
    
    # Set precision
    if precision == 'fp16':
        if not builder.platform_has_fast_fp16:
            print("Warning: FP16 not supported on this platform, using FP32")
        else:
            config.set_flag(trt.BuilderFlag.FP16)
            print("Enabled FP16 precision")
    
    elif precision == 'int8':
        if not builder.platform_has_fast_int8:
            print("Warning: INT8 not supported on this platform, using FP32")
        else:
            config.set_flag(trt.BuilderFlag.INT8)
            # TODO: Add INT8 calibrator
            print("Enabled INT8 precision")
    
    # Deterministic execution for safety (OBEY_PRECISION_CONSTRAINTS replaces STRICT_TYPES in TensorRT 10.x)
    if strict_types:
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        print("Enabled precision constraints (deterministic execution)")
    
    # DLA configuration (Orin only)
    if use_dla:
        if builder.num_DLA_cores == 0:
            print("Warning: No DLA cores available, using GPU only")
        else:
            config.default_device_type = trt.DeviceType.DLA
            config.DLA_core = dla_core
            config.set_flag(trt.BuilderFlag.GPU_FALLBACK)
            print(f"Enabled DLA core {dla_core} with GPU fallback")
    
    # Optimization profile (fixed shapes for automotive)
    if input_shapes is None:
        # Default shapes for automotive use case (11 cameras, H=360 x W=640 images)
        input_shapes = {
            'images': (max_batch_size, 11, 3, 360, 640),
            #'camera_intrinsics': (max_batch_size, 11, 3, 3),
            #'camera_extrinsics': (max_batch_size, 11, 4, 4),
        }
    
    profile = builder.create_optimization_profile()
    
    for input_name, shape in input_shapes.items():
        # For automotive, use fixed shapes (min = opt = max)
        profile.set_shape(input_name, shape, shape, shape)
        print(f"  Input '{input_name}': {shape}")
    
    config.add_optimization_profile(profile)
    
    # Build engine
    print("Building engine (this may take several minutes)...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        raise RuntimeError("Failed to build TensorRT engine")
    
    # Save engine
    Path(engine_path).parent.mkdir(parents=True, exist_ok=True)
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"Engine saved to {engine_path}")
    
    # Save metadata
    metadata = {
        'onnx_path': onnx_path,
        'precision': precision,
        'max_batch_size': max_batch_size,
        'use_dla': use_dla,
        'input_shapes': input_shapes,
    }
    
    metadata_path = engine_path.replace('.trt', '_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Metadata saved to {metadata_path}")
    
    return engine_path


def main():
    """Command line interface for engine building"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Build TensorRT engine for BEVFormer')
    parser.add_argument('--onnx', type=str, required=True, help='Path to ONNX model')
    parser.add_argument('--output', type=str, required=True, help='Output engine path')
    parser.add_argument('--precision', type=str, default='fp16', choices=['fp32', 'fp16', 'int8'])
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--workspace', type=int, default=4, help='Workspace size in GB')
    parser.add_argument('--use_dla', action='store_true', help='Use DLA (Orin only)')
    parser.add_argument('--dla_core', type=int, default=0, choices=[0, 1])
    
    args = parser.parse_args()
    
    # Build engine
    engine_path = build_bevformer_engine(
        onnx_path=args.onnx,
        engine_path=args.output,
        precision=args.precision,
        max_batch_size=args.batch_size,
        workspace_size_gb=args.workspace,
        use_dla=args.use_dla,
        dla_core=args.dla_core,
    )
    
    print(f"\nSuccess! Engine built: {engine_path}")
    print("\nUsage:")
    print(f"  from deployment import TensorRTEngine")
    print(f"  engine = TensorRTEngine('{engine_path}')")
    print(f"  output = engine(images)") #, intrinsics, extrinsics)")


if __name__ == '__main__':
    main()

