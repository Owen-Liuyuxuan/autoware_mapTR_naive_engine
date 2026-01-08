"""End-to-end benchmark suite for BEVFormer model"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple
import time
import json
from pathlib import Path
import os

from models.bevformer_map_model import build_bevformer_map_predictor
from profiling.cuda_profiler import CUDAProfiler, GPUMemoryProfiler


class BenchmarkSuite:
    """
    Comprehensive benchmark suite for BEVFormer model
    
    Measures:
    - Forward pass latency
    - Backward pass latency (training)
    - Memory usage
    - Throughput (samples/second)
    - Component-level timings
    """
    
    def __init__(
        self,
        model_config: Optional[Dict] = None,
        device: str = 'cuda',
        precision: str = 'fp32',
    ):
        """
        Args:
            model_config: Model configuration dict
            device: 'cuda' or 'cpu'
            precision: 'fp32', 'fp16', or 'int8'
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.precision = precision
        
        # Default config
        if model_config is None:
            model_config = {
                'bev_h': 200,
                'bev_w': 200,
                'num_map_queries': 100,
                'decoder_num_layers': 6,
            }
        
        self.model_config = model_config
        
        # Build model
        print(f"Building model on {self.device} with {precision} precision...")
        self.model = build_bevformer_map_predictor(model_config)
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Apply precision settings
        if precision == 'fp16' and self.device.type == 'cuda':
            self.model = self.model.half()
        
        # Profilers
        self.profiler = CUDAProfiler()
        self.mem_profiler = GPUMemoryProfiler()
        
        # Results storage
        self.results = {}
    
    def create_dummy_input(
        self,
        batch_size: int = 1,
        num_cameras: int = 6,
        image_h: int = 640,
        image_w: int = 360,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Create dummy input tensors for benchmarking
        
        Args:
            batch_size: Batch size
            num_cameras: Number of cameras
            image_h: Image height
            image_w: Image width
        
        Returns:
            Tuple of (images, camera_intrinsics, camera_extrinsics)
        """
        images = torch.randn(batch_size, num_cameras, 3, image_h, image_w, device=self.device)
        camera_intrinsics = torch.randn(batch_size, num_cameras, 3, 3, device=self.device)
        camera_extrinsics = torch.randn(batch_size, num_cameras, 4, 4, device=self.device)
        
        if self.precision == 'fp16':
            images = images.half()
            camera_intrinsics = camera_intrinsics.half()
            camera_extrinsics = camera_extrinsics.half()
        
        return images, camera_intrinsics, camera_extrinsics
    
    def benchmark_inference(
        self,
        num_iterations: int = 100,
        warmup_iterations: int = 10,
        batch_size: int = 1,
    ) -> Dict[str, float]:
        """
        Benchmark inference latency
        
        Args:
            num_iterations: Number of iterations to measure
            warmup_iterations: Number of warmup iterations
            batch_size: Batch size
        
        Returns:
            Dictionary with latency statistics
        """
        print(f"\nBenchmarking inference ({num_iterations} iterations, batch_size={batch_size})...")
        
        # Create input
        images, camera_intrinsics, camera_extrinsics = self.create_dummy_input(batch_size=batch_size)
        
        # Warmup
        print(f"Warming up ({warmup_iterations} iterations)...")
        with torch.no_grad():
            for _ in range(warmup_iterations):
                _ = self.model(images, camera_intrinsics, camera_extrinsics)
        
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        
        # Benchmark
        print("Running benchmark...")
        latencies = []
        
        with torch.no_grad():
            for i in range(num_iterations):
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                
                start = time.perf_counter()
                _ = self.model(images, camera_intrinsics, camera_extrinsics)
                
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                
                elapsed = (time.perf_counter() - start) * 1000  # ms
                latencies.append(elapsed)
                
                if (i + 1) % 10 == 0:
                    print(f"  Progress: {i+1}/{num_iterations}")
        
        import numpy as np
        latencies = np.array(latencies)
        
        results = {
            'mean_latency_ms': float(np.mean(latencies)),
            'std_latency_ms': float(np.std(latencies)),
            'min_latency_ms': float(np.min(latencies)),
            'max_latency_ms': float(np.max(latencies)),
            'median_latency_ms': float(np.median(latencies)),
            'p95_latency_ms': float(np.percentile(latencies, 95)),
            'p99_latency_ms': float(np.percentile(latencies, 99)),
            'throughput_fps': 1000.0 * batch_size / np.mean(latencies),
        }
        
        self.results['inference'] = results
        
        print(f"\nInference Results:")
        print(f"  Mean Latency:   {results['mean_latency_ms']:.2f} ms")
        print(f"  P99 Latency:    {results['p99_latency_ms']:.2f} ms")
        print(f"  Throughput:     {results['throughput_fps']:.2f} FPS")
        
        return results
    
    def benchmark_training(
        self,
        num_iterations: int = 50,
        warmup_iterations: int = 5,
        batch_size: int = 1,
    ) -> Dict[str, float]:
        """
        Benchmark training (forward + backward) latency
        
        Args:
            num_iterations: Number of iterations
            warmup_iterations: Number of warmup iterations
            batch_size: Batch size
        
        Returns:
            Dictionary with training statistics
        """
        print(f"\nBenchmarking training ({num_iterations} iterations, batch_size={batch_size})...")
        
        self.model.train()
        
        # Create input
        images, camera_intrinsics, camera_extrinsics = self.create_dummy_input(batch_size=batch_size)
        
        # Simple optimizer for benchmarking
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        
        # Warmup
        print(f"Warming up ({warmup_iterations} iterations)...")
        for _ in range(warmup_iterations):
            optimizer.zero_grad()
            predictions = self.model(images, camera_intrinsics, camera_extrinsics)
            loss = sum([v.sum() for v in predictions.values()])
            loss.backward()
            optimizer.step()
        
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        
        # Benchmark
        print("Running benchmark...")
        forward_times = []
        backward_times = []
        total_times = []
        
        for i in range(num_iterations):
            optimizer.zero_grad()
            
            # Forward pass
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            
            predictions = self.model(images, camera_intrinsics, camera_extrinsics)
            loss = sum([v.sum() for v in predictions.values()])
            
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            forward_time = (time.perf_counter() - start) * 1000
            
            # Backward pass
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            
            loss.backward()
            
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            backward_time = (time.perf_counter() - start) * 1000
            
            optimizer.step()
            
            forward_times.append(forward_time)
            backward_times.append(backward_time)
            total_times.append(forward_time + backward_time)
            
            if (i + 1) % 10 == 0:
                print(f"  Progress: {i+1}/{num_iterations}")
        
        import numpy as np
        
        results = {
            'mean_forward_ms': float(np.mean(forward_times)),
            'mean_backward_ms': float(np.mean(backward_times)),
            'mean_total_ms': float(np.mean(total_times)),
            'throughput_samples_per_sec': 1000.0 * batch_size / np.mean(total_times),
        }
        
        self.results['training'] = results
        
        print(f"\nTraining Results:")
        print(f"  Mean Forward:   {results['mean_forward_ms']:.2f} ms")
        print(f"  Mean Backward:  {results['mean_backward_ms']:.2f} ms")
        print(f"  Mean Total:     {results['mean_total_ms']:.2f} ms")
        print(f"  Throughput:     {results['throughput_samples_per_sec']:.2f} samples/s")
        
        self.model.eval()
        return results
    
    def benchmark_memory(self, batch_size: int = 1) -> Dict[str, float]:
        """
        Benchmark memory usage
        
        Args:
            batch_size: Batch size
        
        Returns:
            Dictionary with memory statistics
        """
        if self.device.type != 'cuda':
            print("Memory profiling only available on CUDA")
            return {}
        
        print(f"\nBenchmarking memory usage (batch_size={batch_size})...")
        
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
        # Create input
        images, camera_intrinsics, camera_extrinsics = self.create_dummy_input(batch_size=batch_size)
        
        # Measure
        torch.cuda.synchronize()
        mem_before = torch.cuda.memory_allocated() / (1024 ** 3)  # GB
        
        with torch.no_grad():
            predictions = self.model(images, camera_intrinsics, camera_extrinsics)
        
        torch.cuda.synchronize()
        mem_after = torch.cuda.memory_allocated() / (1024 ** 3)  # GB
        mem_peak = torch.cuda.max_memory_allocated() / (1024 ** 3)  # GB
        
        results = {
            'memory_before_gb': mem_before,
            'memory_after_gb': mem_after,
            'memory_delta_gb': mem_after - mem_before,
            'memory_peak_gb': mem_peak,
        }
        
        self.results['memory'] = results
        
        print(f"\nMemory Results:")
        print(f"  Before:    {results['memory_before_gb']:.3f} GB")
        print(f"  After:     {results['memory_after_gb']:.3f} GB")
        print(f"  Delta:     {results['memory_delta_gb']:.3f} GB")
        print(f"  Peak:      {results['memory_peak_gb']:.3f} GB")
        
        return results
    
    def run_full_benchmark(
        self,
        inference_iterations: int = 100,
        training_iterations: int = 50,
        batch_size: int = 1,
    ) -> Dict:
        """
        Run complete benchmark suite
        
        Args:
            inference_iterations: Number of inference iterations
            training_iterations: Number of training iterations
            batch_size: Batch size
        
        Returns:
            Complete results dictionary
        """
        print("\n" + "=" * 80)
        print("BEVFormer Benchmark Suite")
        print("=" * 80)
        print(f"Device: {self.device}")
        print(f"Precision: {self.precision}")
        print(f"Model Config: {self.model_config}")
        print("=" * 80)
        
        # Run benchmarks
        self.benchmark_memory(batch_size=batch_size)
        self.benchmark_inference(num_iterations=inference_iterations, batch_size=batch_size)
        self.benchmark_training(num_iterations=training_iterations, batch_size=batch_size)
        
        # Add system info
        self.results['system_info'] = {
            'device': str(self.device),
            'precision': self.precision,
            'model_config': self.model_config,
            'cuda_available': torch.cuda.is_available(),
        }
        
        if torch.cuda.is_available():
            self.results['system_info'].update({
                'device_name': torch.cuda.get_device_name(0),
                'device_capability': torch.cuda.get_device_capability(0),
                'cuda_version': torch.version.cuda,
            })
        
        return self.results
    
    def save_results(self, filepath: str):
        """Save benchmark results to JSON"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"\nBenchmark results saved to {filepath}")


def main():
    """Run benchmark suite from command line"""
    import argparse
    
    parser = argparse.ArgumentParser(description='BEVFormer Benchmark Suite')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--precision', type=str, default='fp32', choices=['fp32', 'fp16'])
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--inference_iters', type=int, default=100)
    parser.add_argument('--training_iters', type=int, default=50)
    parser.add_argument('--output', type=str, default='benchmark_results.json')
    
    args = parser.parse_args()
    
    # Run benchmark
    benchmark = BenchmarkSuite(device=args.device, precision=args.precision)
    results = benchmark.run_full_benchmark(
        inference_iterations=args.inference_iters,
        training_iterations=args.training_iters,
        batch_size=args.batch_size,
    )
    
    # Save results
    benchmark.save_results(args.output)


if __name__ == '__main__':
    main()

