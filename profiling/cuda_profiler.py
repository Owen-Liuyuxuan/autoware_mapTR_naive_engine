"""CUDA Profiling utilities with NVTX markers for Nsight Systems"""

import torch
import time
from contextlib import contextmanager
from typing import Optional, Dict, List
import json
from pathlib import Path

try:
    import nvtx
    NVTX_AVAILABLE = True
except ImportError:
    NVTX_AVAILABLE = False
    print("Warning: NVTX not available. Install with: pip install nvtx")


class CUDAProfiler:
    """
    CUDA profiling utility with NVTX markers and timing measurements
    
    Usage:
        profiler = CUDAProfiler()
        
        with profiler.range("forward_pass"):
            output = model(input)
        
        profiler.print_summary()
        profiler.save_results("profile_results.json")
    """
    
    def __init__(self, enabled: bool = True):
        """
        Args:
            enabled: Whether to enable profiling (can be disabled for production)
        """
        self.enabled = enabled and torch.cuda.is_available()
        self.timings: Dict[str, List[float]] = {}
        self.active_ranges: Dict[str, float] = {}
        
        if self.enabled:
            # Warm up CUDA
            torch.cuda.synchronize()
    
    @contextmanager
    def range(self, name: str, color: Optional[str] = None):
        """
        Context manager for profiling a code section with NVTX markers
        
        Args:
            name: Name of the profiling range
            color: Color for NVTX marker (e.g., 'blue', 'green', 'red')
        
        Example:
            with profiler.range("map_decoder", color="blue"):
                output = model.map_decoder(image_features, intrinsics, extrinsics)
        """
        if not self.enabled:
            yield
            return
        
        # Color mapping for NVTX
        color_map = {
            'blue': 0x0000FF,
            'green': 0x00FF00,
            'red': 0xFF0000,
            'yellow': 0xFFFF00,
            'cyan': 0x00FFFF,
            'magenta': 0xFF00FF,
            'orange': 0xFFA500,
            'purple': 0x800080,
        }
        
        nvtx_color = color_map.get(color, 0x00FF00) if color else None
        
        # Start NVTX range
        if NVTX_AVAILABLE:
            if nvtx_color:
                nvtx.push_range(name, color=nvtx_color)
            else:
                nvtx.push_range(name)
        
        # Start timing
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.perf_counter()
        
        try:
            yield
        finally:
            # End timing
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start_time) * 1000  # Convert to ms
            
            # Record timing
            if name not in self.timings:
                self.timings[name] = []
            self.timings[name].append(elapsed)
            
            # End NVTX range
            if NVTX_AVAILABLE:
                nvtx.pop_range()
    
    def get_summary(self) -> Dict[str, Dict[str, float]]:
        """
        Get summary statistics for all profiled ranges
        
        Returns:
            Dictionary with mean, min, max, std for each range
        """
        import numpy as np
        
        summary = {}
        for name, times in self.timings.items():
            if len(times) > 0:
                times_array = np.array(times)
                summary[name] = {
                    'mean_ms': float(np.mean(times_array)),
                    'std_ms': float(np.std(times_array)),
                    'min_ms': float(np.min(times_array)),
                    'max_ms': float(np.max(times_array)),
                    'median_ms': float(np.median(times_array)),
                    'p95_ms': float(np.percentile(times_array, 95)),
                    'p99_ms': float(np.percentile(times_array, 99)),
                    'count': len(times),
                }
        
        return summary
    
    def print_summary(self, top_n: Optional[int] = None):
        """
        Print profiling summary to console
        
        Args:
            top_n: If specified, only print top N slowest operations
        """
        summary = self.get_summary()
        
        if not summary:
            print("No profiling data collected")
            return
        
        # Sort by mean time
        sorted_items = sorted(summary.items(), key=lambda x: x[1]['mean_ms'], reverse=True)
        
        if top_n:
            sorted_items = sorted_items[:top_n]
        
        print("\n" + "=" * 80)
        print("CUDA Profiling Summary")
        print("=" * 80)
        print(f"{'Operation':<40} {'Mean (ms)':<12} {'Std (ms)':<12} {'P99 (ms)':<12}")
        print("-" * 80)
        
        total_time = 0
        for name, stats in sorted_items:
            print(f"{name:<40} {stats['mean_ms']:>10.2f}  {stats['std_ms']:>10.2f}  {stats['p99_ms']:>10.2f}")
            total_time += stats['mean_ms']
        
        print("-" * 80)
        print(f"{'Total':<40} {total_time:>10.2f}")
        print("=" * 80 + "\n")
    
    def save_results(self, filepath: str):
        """
        Save profiling results to JSON file
        
        Args:
            filepath: Path to save JSON file
        """
        summary = self.get_summary()
        
        output = {
            'summary': summary,
            'raw_timings': {k: list(v) for k, v in self.timings.items()},
            'cuda_available': torch.cuda.is_available(),
            'device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(output, f, indent=2)
        
        print(f"Profiling results saved to {filepath}")
    
    def reset(self):
        """Clear all collected profiling data"""
        self.timings.clear()
        self.active_ranges.clear()


@contextmanager
def nvtx_range(name: str, color: Optional[str] = None):
    """
    Standalone NVTX range context manager (lightweight, no timing)
    
    Args:
        name: Name of the NVTX range
        color: Color for visualization
    
    Example:
        with nvtx_range("my_operation", color="blue"):
            result = expensive_operation()
    """
    if not NVTX_AVAILABLE or not torch.cuda.is_available():
        yield
        return
    
    color_map = {
        'blue': 0x0000FF,
        'green': 0x00FF00,
        'red': 0xFF0000,
        'yellow': 0xFFFF00,
        'cyan': 0x00FFFF,
        'magenta': 0xFF00FF,
        'orange': 0xFFA500,
        'purple': 0x800080,
    }
    
    nvtx_color = color_map.get(color, 0x00FF00) if color else None
    
    if nvtx_color:
        nvtx.push_range(name, color=nvtx_color)
    else:
        nvtx.push_range(name)
    
    try:
        yield
    finally:
        nvtx.pop_range()


class GPUMemoryProfiler:
    """Track GPU memory usage"""
    
    def __init__(self):
        self.enabled = torch.cuda.is_available()
        self.snapshots = []
    
    def snapshot(self, tag: str):
        """Take a memory snapshot with a tag"""
        if not self.enabled:
            return
        
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated() / (1024 ** 3)  # GB
        reserved = torch.cuda.memory_reserved() / (1024 ** 3)  # GB
        
        self.snapshots.append({
            'tag': tag,
            'allocated_gb': allocated,
            'reserved_gb': reserved,
        })
    
    def print_summary(self):
        """Print memory usage summary"""
        if not self.snapshots:
            print("No memory snapshots collected")
            return
        
        print("\n" + "=" * 60)
        print("GPU Memory Usage Summary")
        print("=" * 60)
        print(f"{'Tag':<40} {'Allocated (GB)':<15} {'Reserved (GB)'}")
        print("-" * 60)
        
        for snap in self.snapshots:
            print(f"{snap['tag']:<40} {snap['allocated_gb']:>13.2f}  {snap['reserved_gb']:>13.2f}")
        
        print("=" * 60 + "\n")
    
    def reset(self):
        """Clear snapshots"""
        self.snapshots.clear()

