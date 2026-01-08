"""Orin-specific deployment utilities"""

import torch
import time
import json
from pathlib import Path
from typing import Dict, Optional

from deployment.tensorrt_engine import TensorRTEngine, build_bevformer_engine
from profiling.automotive_profile import OrinProfiler


class OrinDeployment:
    """
    NVIDIA Orin deployment manager for BEVFormer
    
    Handles:
    - TensorRT engine optimization for Orin
    - DLA (Deep Learning Accelerator) configuration
    - Power mode management
    - Real-time performance validation
    """
    
    def __init__(
        self,
        engine_path: str,
        power_mode: str = 'MAXN',  # MAXN, 50W, 30W, 15W
        use_dla: bool = False,
        dla_core: int = 0,
    ):
        """
        Args:
            engine_path: Path to TensorRT engine
            power_mode: Orin power mode (MAXN for maximum performance)
            use_dla: Whether to use DLA cores
            dla_core: Which DLA core to use (0 or 1)
        """
        self.engine_path = engine_path
        self.power_mode = power_mode
        self.use_dla = use_dla
        self.dla_core = dla_core
        
        # Check if running on Orin
        self.is_orin = self._detect_orin()
        
        if self.is_orin:
            print(f"Detected NVIDIA Orin")
            self._configure_power_mode()
        else:
            print("Warning: Not running on Orin, some features unavailable")
        
        # Load TensorRT engine
        print(f"Loading TensorRT engine: {engine_path}")
        self.engine = TensorRTEngine(engine_path)
        
        # Profiler
        self.profiler = OrinProfiler() if self.is_orin else None
    
    def _detect_orin(self) -> bool:
        """Detect if running on NVIDIA Orin"""
        try:
            if not torch.cuda.is_available():
                return False
            device_name = torch.cuda.get_device_name(0).lower()
            return 'orin' in device_name or 'jetson' in device_name
        except:
            return False
    
    def _configure_power_mode(self):
        """Configure Orin power mode"""
        import subprocess
        
        try:
            # Set nvpmodel power mode
            # 0=MAXN, 1=50W, 2=30W, 3=15W (exact mapping may vary)
            power_modes = {
                'MAXN': 0,
                '50W': 1,
                '30W': 2,
                '15W': 3,
            }
            
            mode_id = power_modes.get(self.power_mode, 0)
            
            subprocess.run(
                ['sudo', 'nvpmodel', '-m', str(mode_id)],
                check=True,
                capture_output=True
            )
            
            print(f"Set power mode to {self.power_mode}")
        
        except Exception as e:
            print(f"Warning: Could not set power mode: {e}")
    
    def validate_realtime_performance(
        self,
        target_latency_ms: float = 50.0,
        target_fps: float = 20.0,
        duration_minutes: float = 5.0,
    ) -> Dict:
        """
        Validate real-time performance on Orin
        
        Automotive requirements:
        - P99 latency < 50ms
        - Sustained FPS > 20
        - Thermal stability (no throttling)
        - Consistent latency (low jitter)
        
        Args:
            target_latency_ms: P99 latency target (default 50ms)
            target_fps: Minimum FPS target (default 20)
            duration_minutes: Test duration
        
        Returns:
            Validation results dictionary
        """
        print(f"\n{'='*80}")
        print(f"Orin Real-Time Performance Validation")
        print(f"{'='*80}")
        print(f"  Target P99 Latency: <{target_latency_ms}ms")
        print(f"  Target FPS: >{target_fps}")
        print(f"  Duration: {duration_minutes} minutes")
        print(f"{'='*80}\n")
        
        # Create dummy inputs
        images = torch.randn(1, 6, 3, 360, 640, device='cuda')
        intrinsics = torch.randn(1, 6, 3, 3, device='cuda')
        extrinsics = torch.randn(1, 6, 4, 4, device='cuda')
        
        # Warmup
        print("Warming up...")
        for _ in range(20):
            _ = self.engine(images, intrinsics, extrinsics)
        
        torch.cuda.synchronize()
        
        # Run validation
        print(f"Running validation for {duration_minutes} minutes...")
        
        start_time = time.time()
        duration_sec = duration_minutes * 60
        
        latencies = []
        thermal_samples = []
        iteration = 0
        
        while (time.time() - start_time) < duration_sec:
            # Measure latency
            torch.cuda.synchronize()
            iter_start = time.perf_counter()
            
            _ = self.engine(images, intrinsics, extrinsics)
            
            torch.cuda.synchronize()
            latency = (time.perf_counter() - iter_start) * 1000  # ms
            
            latencies.append(latency)
            
            # Sample thermal (if on Orin)
            if self.profiler:
                temp = self.profiler.read_thermal()
                if temp:
                    thermal_samples.append(temp)
            
            iteration += 1
            
            # Progress update
            if iteration % 100 == 0:
                elapsed = time.time() - start_time
                current_fps = iteration / elapsed
                print(f"  Progress: {elapsed:.1f}s / {duration_sec:.1f}s, "
                      f"FPS: {current_fps:.1f}, Latency: {latency:.2f}ms")
        
        # Compute statistics
        import numpy as np
        latencies = np.array(latencies)
        
        results = {
            'duration_sec': time.time() - start_time,
            'iterations': iteration,
            'mean_latency_ms': float(np.mean(latencies)),
            'median_latency_ms': float(np.median(latencies)),
            'p95_latency_ms': float(np.percentile(latencies, 95)),
            'p99_latency_ms': float(np.percentile(latencies, 99)),
            'p999_latency_ms': float(np.percentile(latencies, 99.9)),
            'max_latency_ms': float(np.max(latencies)),
            'min_latency_ms': float(np.min(latencies)),
            'jitter_ms': float(np.max(latencies) - np.min(latencies)),
            'avg_fps': iteration / (time.time() - start_time),
        }
        
        if thermal_samples:
            results['thermal_mean_c'] = float(np.mean(thermal_samples))
            results['thermal_max_c'] = float(np.max(thermal_samples))
            results['thermal_min_c'] = float(np.min(thermal_samples))
        
        # Check against targets
        results['meets_latency_target'] = results['p99_latency_ms'] < target_latency_ms
        results['meets_fps_target'] = results['avg_fps'] > target_fps
        results['stable'] = results['max_latency_ms'] / results['mean_latency_ms'] < 1.5
        
        results['validation_passed'] = (
            results['meets_latency_target'] and
            results['meets_fps_target'] and
            results['stable']
        )
        
        # Print results
        print(f"\n{'='*80}")
        print(f"Validation Results")
        print(f"{'='*80}")
        print(f"  Iterations:        {results['iterations']}")
        print(f"  Duration:          {results['duration_sec']:.1f}s")
        print(f"")
        print(f"Latency:")
        print(f"  Mean:              {results['mean_latency_ms']:.2f}ms")
        print(f"  Median:            {results['median_latency_ms']:.2f}ms")
        print(f"  P95:               {results['p95_latency_ms']:.2f}ms")
        print(f"  P99:               {results['p99_latency_ms']:.2f}ms {'✓' if results['meets_latency_target'] else '✗'}")
        print(f"  P99.9:             {results['p999_latency_ms']:.2f}ms")
        print(f"  Max:               {results['max_latency_ms']:.2f}ms")
        print(f"  Jitter:            {results['jitter_ms']:.2f}ms")
        print(f"")
        print(f"Throughput:")
        print(f"  Average FPS:       {results['avg_fps']:.1f} {'✓' if results['meets_fps_target'] else '✗'}")
        
        if thermal_samples:
            print(f"")
            print(f"Thermal:")
            print(f"  Mean:              {results['thermal_mean_c']:.1f}°C")
            print(f"  Max:               {results['thermal_max_c']:.1f}°C")
        
        print(f"")
        print(f"Stability:           {'PASS' if results['stable'] else 'FAIL'}")
        print(f"")
        print(f"{'='*80}")
        print(f"Overall:             {'✓ PASS' if results['validation_passed'] else '✗ FAIL'}")
        print(f"{'='*80}\n")
        
        return results
    
    def save_validation_report(self, results: Dict, output_path: str):
        """Save validation report to JSON"""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Validation report saved to {output_path}")


def deploy_to_orin(
    pytorch_checkpoint: str,
    output_dir: str,
    precision: str = 'fp16',
    use_dla: bool = False,
    validate: bool = True,
):
    """
    Complete deployment pipeline to NVIDIA Orin
    
    Steps:
    1. Export PyTorch to ONNX
    2. Build TensorRT engine (FP16/INT8)
    3. Validate real-time performance
    4. Generate deployment report
    
    Args:
        pytorch_checkpoint: Path to trained PyTorch checkpoint
        output_dir: Directory for deployment artifacts
        precision: 'fp16' or 'int8'
        use_dla: Whether to use DLA cores
        validate: Whether to run validation
    """
    from deployment.onnx_export import export_bevformer_to_onnx
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"BEVFormer Orin Deployment Pipeline")
    print(f"{'='*80}")
    print(f"  Input: {pytorch_checkpoint}")
    print(f"  Output: {output_dir}")
    print(f"  Precision: {precision}")
    print(f"  Use DLA: {use_dla}")
    print(f"{'='*80}\n")
    
    # Step 1: Export to ONNX
    print("Step 1/3: Exporting to ONNX...")
    onnx_path = output_dir / "bevformer.onnx"
    export_bevformer_to_onnx(
        model_checkpoint=pytorch_checkpoint,
        output_path=str(onnx_path),
    )
    
    # Step 2: Build TensorRT engine
    print("\nStep 2/3: Building TensorRT engine...")
    engine_path = output_dir / f"bevformer_{precision}.trt"
    build_bevformer_engine(
        onnx_path=str(onnx_path),
        engine_path=str(engine_path),
        precision=precision,
        use_dla=use_dla,
    )
    
    # Step 3: Validate
    if validate:
        print("\nStep 3/3: Validating performance...")
        deployment = OrinDeployment(str(engine_path), use_dla=use_dla)
        results = deployment.validate_realtime_performance(duration_minutes=5.0)
        
        # Save report
        report_path = output_dir / "validation_report.json"
        deployment.save_validation_report(results, str(report_path))
        
        if results['validation_passed']:
            print(f"\n✓ Deployment successful! Ready for production.")
        else:
            print(f"\n✗ Validation failed. Check report for details.")
    
    print(f"\nDeployment artifacts in: {output_dir}")
    print(f"  - ONNX model: {onnx_path.name}")
    print(f"  - TensorRT engine: {engine_path.name}")
    if validate:
        print(f"  - Validation report: validation_report.json")


def main():
    """Command line interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Deploy BEVFormer to NVIDIA Orin')
    parser.add_argument('--checkpoint', type=str, required=True, help='PyTorch checkpoint')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--precision', type=str, default='fp16', choices=['fp16', 'int8'])
    parser.add_argument('--use_dla', action='store_true', help='Use DLA cores')
    parser.add_argument('--validate', action='store_true', help='Run validation')
    parser.add_argument('--validation_only', action='store_true',
                       help='Only run validation on existing engine')
    parser.add_argument('--engine', type=str, help='Path to existing engine (for validation only)')
    
    args = parser.parse_args()
    
    if args.validation_only:
        if not args.engine:
            parser.error("--engine required for --validation_only")
        
        # Run validation only
        deployment = OrinDeployment(args.engine)
        results = deployment.validate_realtime_performance()
        
        if args.output_dir:
            report_path = Path(args.output_dir) / "validation_report.json"
            deployment.save_validation_report(results, str(report_path))
    
    else:
        # Full deployment
        deploy_to_orin(
            pytorch_checkpoint=args.checkpoint,
            output_dir=args.output_dir,
            precision=args.precision,
            use_dla=args.use_dla,
            validate=args.validate,
        )


if __name__ == '__main__':
    main()

