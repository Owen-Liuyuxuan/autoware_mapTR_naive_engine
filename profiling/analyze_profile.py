"""Analyze Nsight Systems profiling output"""

import json
import argparse
from pathlib import Path
from typing import Dict, List
import sys


def parse_nsight_report(report_path: str) -> Dict:
    """
    Parse Nsight Systems report (exported as JSON)
    
    Args:
        report_path: Path to Nsight Systems JSON export
    
    Returns:
        Parsed report data
    """
    with open(report_path, 'r') as f:
        data = json.load(f)
    
    return data


def analyze_kernel_performance(data: Dict) -> Dict:
    """
    Analyze CUDA kernel performance from Nsight data
    
    Args:
        data: Parsed Nsight report
    
    Returns:
        Analysis results
    """
    # This is a placeholder - actual Nsight JSON format varies
    # In practice, you'd parse the specific format of your Nsight export
    
    kernels = {}
    
    if 'kernels' in data:
        for kernel in data['kernels']:
            name = kernel.get('name', 'unknown')
            duration = kernel.get('duration_ns', 0) / 1e6  # Convert to ms
            
            if name not in kernels:
                kernels[name] = []
            kernels[name].append(duration)
    
    # Compute statistics
    import numpy as np
    
    kernel_stats = {}
    for name, durations in kernels.items():
        if len(durations) > 0:
            kernel_stats[name] = {
                'count': len(durations),
                'total_ms': sum(durations),
                'mean_ms': np.mean(durations),
                'std_ms': np.std(durations),
                'min_ms': np.min(durations),
                'max_ms': np.max(durations),
            }
    
    return kernel_stats


def print_analysis(kernel_stats: Dict):
    """Print analysis results"""
    print("\n" + "=" * 80)
    print("Nsight Systems Profile Analysis")
    print("=" * 80)
    
    if not kernel_stats:
        print("No kernel data found in report")
        return
    
    # Sort by total time
    sorted_kernels = sorted(kernel_stats.items(), key=lambda x: x[1]['total_ms'], reverse=True)
    
    print(f"{'Kernel Name':<50} {'Count':<8} {'Total (ms)':<12} {'Mean (ms)':<12}")
    print("-" * 80)
    
    total_time = 0
    for name, stats in sorted_kernels[:20]:  # Top 20
        print(f"{name[:48]:<50} {stats['count']:<8} {stats['total_ms']:>10.2f}  {stats['mean_ms']:>10.2f}")
        total_time += stats['total_ms']
    
    print("-" * 80)
    print(f"{'Total (top 20)':<50} {'':<8} {total_time:>10.2f}")
    print("=" * 80 + "\n")


def compare_profiles(baseline_path: str, optimized_path: str):
    """
    Compare two profiling runs (baseline vs optimized)
    
    Args:
        baseline_path: Path to baseline profile JSON
        optimized_path: Path to optimized profile JSON
    """
    print("\n" + "=" * 80)
    print("Profile Comparison: Baseline vs Optimized")
    print("=" * 80)
    
    # Load both profiles
    with open(baseline_path, 'r') as f:
        baseline = json.load(f)
    
    with open(optimized_path, 'r') as f:
        optimized = json.load(f)
    
    # Extract key metrics
    baseline_metrics = baseline.get('summary', {})
    optimized_metrics = optimized.get('summary', {})
    
    # Compare each operation
    print(f"{'Operation':<40} {'Baseline (ms)':<15} {'Optimized (ms)':<15} {'Speedup'}")
    print("-" * 80)
    
    for op_name in baseline_metrics.keys():
        if op_name in optimized_metrics:
            baseline_time = baseline_metrics[op_name].get('mean_ms', 0)
            optimized_time = optimized_metrics[op_name].get('mean_ms', 0)
            
            if optimized_time > 0:
                speedup = baseline_time / optimized_time
                speedup_str = f"{speedup:.2f}x"
            else:
                speedup_str = "N/A"
            
            print(f"{op_name[:38]:<40} {baseline_time:>13.2f}  {optimized_time:>13.2f}  {speedup_str:>10}")
    
    print("=" * 80 + "\n")


def main():
    """Command line interface for profile analysis"""
    parser = argparse.ArgumentParser(description='Analyze Nsight Systems profiling output')
    parser.add_argument('--report', type=str, help='Path to Nsight Systems JSON export')
    parser.add_argument('--compare', nargs=2, metavar=('BASELINE', 'OPTIMIZED'),
                      help='Compare two profiling runs')
    parser.add_argument('--output', type=str, help='Output file for analysis results')
    
    args = parser.parse_args()
    
    if args.compare:
        compare_profiles(args.compare[0], args.compare[1])
    elif args.report:
        data = parse_nsight_report(args.report)
        kernel_stats = analyze_kernel_performance(data)
        print_analysis(kernel_stats)
        
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(kernel_stats, f, indent=2)
            print(f"Analysis saved to {args.output}")
    else:
        parser.print_help()


if __name__ == '__main__':
    main()

