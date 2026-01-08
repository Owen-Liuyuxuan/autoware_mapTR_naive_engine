"""Automotive-specific profiling for NVIDIA Orin"""

import torch
import time
from typing import Dict, List, Optional
import json
from pathlib import Path
import psutil
import subprocess


class OrinProfiler:
    """
    NVIDIA Orin-specific profiling utilities
    
    Measures:
    - GPU power consumption
    - Thermal state
    - DLA utilization
    - Latency jitter (99th percentile)
    """
    
    def __init__(self):
        self.is_orin = self._detect_orin()
        self.thermal_samples = []
        self.power_samples = []
        self.latency_samples = []
    
    def _detect_orin(self) -> bool:
        """Detect if running on NVIDIA Orin"""
        try:
            # Check for Orin-specific features
            if not torch.cuda.is_available():
                return False
            
            device_name = torch.cuda.get_device_name(0).lower()
            return 'orin' in device_name or 'jetson' in device_name
        except:
            return False
    
    def read_thermal(self) -> Optional[float]:
        """Read GPU thermal zone temperature (Celsius)"""
        if not self.is_orin:
            return None
        
        try:
            # Orin thermal zone path
            thermal_path = "/sys/devices/virtual/thermal/thermal_zone0/temp"
            with open(thermal_path, 'r') as f:
                # Temperature in millidegrees
                temp = float(f.read().strip()) / 1000.0
            return temp
        except:
            return None
    
    def read_power(self) -> Optional[float]:
        """Read GPU power consumption (Watts)"""
        if not self.is_orin:
            return None
        
        try:
            # Use tegrastats on Orin
            result = subprocess.run(
                ['tegrastats', '--interval', '100', '--stop'],
                capture_output=True,
                text=True,
                timeout=1
            )
            
            # Parse power from output
            # Format: "VDD_GPU_SOC 1234mW"
            for line in result.stdout.split('\n'):
                if 'VDD_GPU' in line:
                    power_str = line.split('VDD_GPU')[1].split('mW')[0].strip()
                    return float(power_str) / 1000.0  # Convert to Watts
        except:
            pass
        
        return None
    
    def measure_latency_jitter(
        self,
        model: torch.nn.Module,
        input_data: tuple,
        num_iterations: int = 100,
    ) -> Dict[str, float]:
        """
        Measure latency jitter (critical for automotive safety)
        
        Args:
            model: Model to benchmark
            input_data: Tuple of input tensors
            num_iterations: Number of iterations
        
        Returns:
            Dictionary with latency statistics including jitter
        """
        print(f"\nMeasuring latency jitter ({num_iterations} iterations)...")
        
        latencies = []
        
        # Warmup
        with torch.no_grad():
            for _ in range(10):
                _ = model(*input_data)
        
        torch.cuda.synchronize()
        
        # Measure
        with torch.no_grad():
            for i in range(num_iterations):
                torch.cuda.synchronize()
                start = time.perf_counter()
                
                _ = model(*input_data)
                
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - start) * 1000  # ms
                
                latencies.append(elapsed)
                
                # Sample thermal during measurement
                temp = self.read_thermal()
                if temp is not None:
                    self.thermal_samples.append(temp)
        
        import numpy as np
        latencies = np.array(latencies)
        
        results = {
            'mean_ms': float(np.mean(latencies)),
            'median_ms': float(np.median(latencies)),
            'std_ms': float(np.std(latencies)),
            'min_ms': float(np.min(latencies)),
            'max_ms': float(np.max(latencies)),
            'p95_ms': float(np.percentile(latencies, 95)),
            'p99_ms': float(np.percentile(latencies, 99)),
            'p999_ms': float(np.percentile(latencies, 99.9)),
            'jitter_ms': float(np.max(latencies) - np.min(latencies)),
            'meets_realtime': float(np.percentile(latencies, 99)) < 50.0,  # <50ms target
        }
        
        self.latency_samples = latencies.tolist()
        
        print(f"\nLatency Jitter Results:")
        print(f"  Mean:       {results['mean_ms']:.2f} ms")
        print(f"  P99:        {results['p99_ms']:.2f} ms")
        print(f"  P99.9:      {results['p999_ms']:.2f} ms")
        print(f"  Jitter:     {results['jitter_ms']:.2f} ms")
        print(f"  RT Target:  {'PASS' if results['meets_realtime'] else 'FAIL'} (<50ms P99)")
        
        return results
    
    def thermal_stress_test(
        self,
        model: torch.nn.Module,
        input_data: tuple,
        duration_minutes: float = 5.0,
    ) -> Dict[str, any]:
        """
        Run thermal stress test (continuous inference)
        
        Args:
            model: Model to test
            input_data: Input tensors
            duration_minutes: Test duration in minutes
        
        Returns:
            Thermal statistics
        """
        if not self.is_orin:
            print("Thermal stress test only available on Orin")
            return {}
        
        print(f"\nRunning thermal stress test ({duration_minutes} minutes)...")
        print("Monitoring temperature and performance...")
        
        duration_sec = duration_minutes * 60
        start_time = time.time()
        iteration = 0
        
        thermal_history = []
        latency_history = []
        throttled = False
        
        with torch.no_grad():
            while (time.time() - start_time) < duration_sec:
                # Measure latency
                torch.cuda.synchronize()
                iter_start = time.perf_counter()
                
                _ = model(*input_data)
                
                torch.cuda.synchronize()
                latency = (time.perf_counter() - iter_start) * 1000
                
                # Sample thermal
                temp = self.read_thermal()
                
                if temp is not None:
                    thermal_history.append(temp)
                    
                    # Check for throttling (latency spike with high temp)
                    if len(latency_history) > 0:
                        if latency > latency_history[0] * 1.5 and temp > 70:
                            throttled = True
                
                latency_history.append(latency)
                iteration += 1
                
                # Progress update
                if iteration % 100 == 0:
                    elapsed = time.time() - start_time
                    print(f"  Progress: {elapsed:.1f}s / {duration_sec:.1f}s, "
                          f"Temp: {temp:.1f}°C, Latency: {latency:.2f}ms")
        
        import numpy as np
        
        results = {
            'duration_sec': time.time() - start_time,
            'iterations': iteration,
            'thermal_mean_c': float(np.mean(thermal_history)) if thermal_history else None,
            'thermal_max_c': float(np.max(thermal_history)) if thermal_history else None,
            'thermal_min_c': float(np.min(thermal_history)) if thermal_history else None,
            'latency_mean_ms': float(np.mean(latency_history)),
            'latency_max_ms': float(np.max(latency_history)),
            'latency_p99_ms': float(np.percentile(latency_history, 99)),
            'throttled': throttled,
            'stable': not throttled and (np.max(latency_history) / np.mean(latency_history) < 1.3),
        }
        
        print(f"\nThermal Stress Test Results:")
        print(f"  Duration:      {results['duration_sec']:.1f} s")
        print(f"  Iterations:    {results['iterations']}")
        print(f"  Temp (mean):   {results['thermal_mean_c']:.1f}°C")
        print(f"  Temp (max):    {results['thermal_max_c']:.1f}°C")
        print(f"  Latency P99:   {results['latency_p99_ms']:.2f} ms")
        print(f"  Throttled:     {results['throttled']}")
        print(f"  Stable:        {'PASS' if results['stable'] else 'FAIL'}")
        
        return results
    
    def save_results(self, filepath: str):
        """Save profiling results"""
        results = {
            'is_orin': self.is_orin,
            'thermal_samples': self.thermal_samples,
            'power_samples': self.power_samples,
            'latency_samples': self.latency_samples,
        }
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nOrin profiling results saved to {filepath}")


def main():
    """Run Orin profiling from command line"""
    import argparse
    
    from models.bevformer_map_model import build_bevformer_map_predictor
    
    parser = argparse.ArgumentParser(description='Orin-specific profiling')
    parser.add_argument('--test', type=str, choices=['jitter', 'thermal', 'both'], default='both')
    parser.add_argument('--duration', type=float, default=5.0, help='Thermal test duration (minutes)')
    parser.add_argument('--iterations', type=int, default=100, help='Jitter test iterations')
    parser.add_argument('--output', type=str, default='orin_profile.json')
    
    args = parser.parse_args()
    
    # Build model
    print("Building BEVFormer model...")
    model = build_bevformer_map_predictor({'bev_h': 200, 'bev_w': 200})
    model = model.cuda().eval()
    
    # Create dummy input
    images = torch.randn(1, 6, 3, 360, 640).cuda()
    intrinsics = torch.randn(1, 6, 3, 3).cuda()
    extrinsics = torch.randn(1, 6, 4, 4).cuda()
    input_data = (images, intrinsics, extrinsics)
    
    # Run profiling
    profiler = OrinProfiler()
    
    if args.test in ['jitter', 'both']:
        profiler.measure_latency_jitter(model, input_data, num_iterations=args.iterations)
    
    if args.test in ['thermal', 'both']:
        profiler.thermal_stress_test(model, input_data, duration_minutes=args.duration)
    
    # Save results
    profiler.save_results(args.output)


if __name__ == '__main__':
    main()

