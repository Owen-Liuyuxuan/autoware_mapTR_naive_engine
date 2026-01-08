"""
Training System Profiler for BEVFormer Map Predictor

Comprehensive profiling to identify bottlenecks in training:
- Data loading (disk I/O, transforms, collation)
- Forward pass (backbone, decoder)
- Loss computation (Hungarian matching)
- Backward pass

Usage:
    python -m bevformer_map.profiling.training_profiler \
        --train_data /path/to/data.json \
        --num_iterations 10
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import time
import argparse
import json
import os
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict
import statistics

from models.bevformer_map_model import build_bevformer_map_predictor
from data.dataset import BEVMapDataset, collate_fn
from data.transforms import BEVMapTransforms
from losses.map_loss import MapReconstructionLoss


class CUDATimer:
    """Accurate GPU timing using CUDA events"""
    
    def __init__(self, enabled: bool = True):
        self.enabled = enabled and torch.cuda.is_available()
        self.start_event = None
        self.end_event = None
        
    def __enter__(self):
        if self.enabled:
            self.start_event = torch.cuda.Event(enable_timing=True)
            self.end_event = torch.cuda.Event(enable_timing=True)
            self.start_event.record()
        else:
            self.start_time = time.perf_counter()
        return self
    
    def __exit__(self, *args):
        if self.enabled:
            self.end_event.record()
            torch.cuda.synchronize()
            self.elapsed_ms = self.start_event.elapsed_time(self.end_event)
        else:
            self.elapsed_ms = (time.perf_counter() - self.start_time) * 1000


class CPUTimer:
    """Simple CPU timing"""
    
    def __enter__(self):
        self.start_time = time.perf_counter()
        return self
    
    def __exit__(self, *args):
        self.elapsed_ms = (time.perf_counter() - self.start_time) * 1000


class TrainingProfiler:
    """
    Comprehensive profiler for BEVFormer training pipeline
    
    Profiles:
    1. Data loading (per-component breakdown)
    2. Forward pass (each model component separately)
    3. Loss computation (Hungarian matching + loss functions)
    4. Backward pass
    5. GPU memory and utilization
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
        warmup_iterations: int = 3,
    ):
        self.model = model
        self.train_loader = train_loader
        self.criterion = criterion
        self.device = device
        self.warmup_iterations = warmup_iterations
        
        # Results storage
        self.timing_results: Dict[str, List[float]] = defaultdict(list)
        self.memory_results: Dict[str, List[float]] = defaultdict(list)
        
        # Check CUDA ops availability (kept for reference)
        self.cuda_ops_status = self._check_cuda_ops()
        
    def _check_cuda_ops(self) -> Dict[str, bool]:
        """Check availability of custom CUDA operations"""
        status = {
            'cuda_available': torch.cuda.is_available(),
            'deformable_sampling_cuda': False,
            'pillar_projection_cuda': False,
        }
        
        try:
            from cuda_ops.deformable_sampling import CUDA_AVAILABLE
            status['deformable_sampling_cuda'] = CUDA_AVAILABLE
        except ImportError:
            pass
        
        return status
    
    def _get_gpu_memory_mb(self) -> float:
        """Get current GPU memory usage in MB"""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / (1024 * 1024)
        return 0.0
    
    def _get_gpu_memory_cached_mb(self) -> float:
        """Get cached GPU memory in MB"""
        if torch.cuda.is_available():
            return torch.cuda.memory_reserved() / (1024 * 1024)
        return 0.0
    
    def profile_data_loading(self, num_batches: int = 10) -> Dict[str, float]:
        """
        Profile data loading pipeline
        
        Returns:
            Dict with timing breakdown for data loading
        """
        print("\n" + "="*60)
        print("PROFILING: Data Loading")
        print("="*60)
        
        load_times = []
        
        # Reset dataloader
        data_iter = iter(self.train_loader)
        
        for i in range(num_batches):
            with CPUTimer() as timer:
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(self.train_loader)
                    batch = next(data_iter)
            
            load_times.append(timer.elapsed_ms)
            
            if i == 0:
                print(f"  First batch (includes startup): {timer.elapsed_ms:.2f} ms")
        
        # Exclude first batch (startup overhead)
        if len(load_times) > 1:
            load_times = load_times[1:]
        
        results = {
            'mean_ms': statistics.mean(load_times),
            'std_ms': statistics.stdev(load_times) if len(load_times) > 1 else 0,
            'min_ms': min(load_times),
            'max_ms': max(load_times),
        }
        
        print(f"  Mean: {results['mean_ms']:.2f} ms ± {results['std_ms']:.2f} ms")
        print(f"  Range: [{results['min_ms']:.2f}, {results['max_ms']:.2f}] ms")
        
        return results
    
    def profile_forward_components(
        self,
        batch: Dict[str, torch.Tensor],
        num_runs: int = 5,
    ) -> Dict[str, Dict[str, float]]:
        """
        Profile each forward pass component separately
        
        Returns:
            Dict with timing for each component
        """
        print("\n" + "="*60)
        print("PROFILING: Forward Pass Components")
        print("="*60)
        
        # Move batch to device
        images = batch['images'].to(self.device)
        camera_intrinsics = batch['camera_intrinsics'].to(self.device)
        camera_extrinsics = batch['camera_extrinsics'].to(self.device)
        
        self.model.eval()
        
        component_times = defaultdict(list)
        
        # Warmup
        with torch.no_grad():
            for _ in range(self.warmup_iterations):
                _ = self.model(images, camera_intrinsics, camera_extrinsics)
        
        # Profile each component
        for run in range(num_runs):
            with torch.no_grad():
                B = images.shape[0]
                
                # 1. Image Backbone
                with CUDATimer() as timer:
                    image_features = self.model.image_backbone(images)
                component_times['backbone'].append(timer.elapsed_ms)
                
                # 2. Direct cross-attention decoder
                with CUDATimer() as timer:
                    predictions = self.model.map_decoder(
                        image_features=image_features,
                        camera_intrinsics=camera_intrinsics,
                        camera_extrinsics=camera_extrinsics,
                    )
                component_times['map_decoder'].append(timer.elapsed_ms)
        
        # Compute statistics
        results = {}
        total_mean = 0
        
        for component, times in component_times.items():
            mean = statistics.mean(times)
            std = statistics.stdev(times) if len(times) > 1 else 0
            results[component] = {
                'mean_ms': mean,
                'std_ms': std,
                'min_ms': min(times),
                'max_ms': max(times),
            }
            total_mean += mean
            print(f"  {component}: {mean:.2f} ms ± {std:.2f} ms")
        
        results['total'] = {'mean_ms': total_mean}
        print(f"  TOTAL: {total_mean:.2f} ms")
        
        # Calculate percentages
        print("\n  Percentage breakdown:")
        for component, data in results.items():
            if component != 'total':
                pct = (data['mean_ms'] / total_mean) * 100
                print(f"    {component}: {pct:.1f}%")
        
        return results
    
    def profile_loss_and_backward(
        self,
        batch: Dict[str, torch.Tensor],
        num_runs: int = 5,
    ) -> Dict[str, Dict[str, float]]:
        """
        Profile loss computation and backward pass
        """
        print("\n" + "="*60)
        print("PROFILING: Loss + Backward Pass")
        print("="*60)
        
        # Move batch to device
        images = batch['images'].to(self.device)
        camera_intrinsics = batch['camera_intrinsics'].to(self.device)
        camera_extrinsics = batch['camera_extrinsics'].to(self.device)
        map_elements = {k: v.to(self.device) for k, v in batch['map_elements'].items()}
        
        self.model.train()
        
        component_times = defaultdict(list)
        
        # Warmup
        for _ in range(self.warmup_iterations):
            predictions = self.model(images, camera_intrinsics, camera_extrinsics)
            losses = self.criterion(predictions, map_elements)
            losses['loss'].backward()
            self.model.zero_grad()
        
        # Profile
        for run in range(num_runs):
            # Forward pass (for reference)
            with CUDATimer() as timer:
                predictions = self.model(images, camera_intrinsics, camera_extrinsics)
            component_times['forward'].append(timer.elapsed_ms)
            
            # Loss computation (includes Hungarian matching)
            with CUDATimer() as timer:
                losses = self.criterion(predictions, map_elements)
            component_times['loss_compute'].append(timer.elapsed_ms)
            
            # Backward pass
            with CUDATimer() as timer:
                losses['loss'].backward()
            component_times['backward'].append(timer.elapsed_ms)
            
            self.model.zero_grad()
        
        # Compute statistics
        results = {}
        total_mean = 0
        
        for component, times in component_times.items():
            mean = statistics.mean(times)
            std = statistics.stdev(times) if len(times) > 1 else 0
            results[component] = {
                'mean_ms': mean,
                'std_ms': std,
            }
            total_mean += mean
            print(f"  {component}: {mean:.2f} ms ± {std:.2f} ms")
        
        results['total'] = {'mean_ms': total_mean}
        print(f"  TOTAL iteration time: {total_mean:.2f} ms ({total_mean/1000:.2f} s)")
        
        return results
    
    def profile_full_iteration(
        self,
        num_iterations: int = 10,
    ) -> Dict[str, Any]:
        """
        Profile complete training iterations end-to-end
        """
        print("\n" + "="*60)
        print("PROFILING: Full Training Iterations")
        print("="*60)
        
        self.model.train()
        iteration_times = []
        
        data_iter = iter(self.train_loader)
        
        # Warmup
        print(f"  Warmup ({self.warmup_iterations} iterations)...")
        for _ in range(self.warmup_iterations):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(self.train_loader)
                batch = next(data_iter)
            
            images = batch['images'].to(self.device)
            camera_intrinsics = batch['camera_intrinsics'].to(self.device)
            camera_extrinsics = batch['camera_extrinsics'].to(self.device)
            map_elements = {k: v.to(self.device) for k, v in batch['map_elements'].items()}
            
            predictions = self.model(images, camera_intrinsics, camera_extrinsics)
            losses = self.criterion(predictions, map_elements)
            losses['loss'].backward()
            self.model.zero_grad()
        
        # Profile
        print(f"  Profiling ({num_iterations} iterations)...")
        
        # Record initial GPU memory
        torch.cuda.reset_peak_memory_stats()
        
        for i in range(num_iterations):
            torch.cuda.synchronize()
            start_time = time.perf_counter()
            
            # Data loading
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(self.train_loader)
                batch = next(data_iter)
            
            # Move to GPU
            images = batch['images'].to(self.device)
            camera_intrinsics = batch['camera_intrinsics'].to(self.device)
            camera_extrinsics = batch['camera_extrinsics'].to(self.device)
            map_elements = {k: v.to(self.device) for k, v in batch['map_elements'].items()}
            
            # Forward
            predictions = self.model(images, camera_intrinsics, camera_extrinsics)
            
            # Loss
            losses = self.criterion(predictions, map_elements)
            
            # Backward
            losses['loss'].backward()
            
            # Optimizer step (simulate)
            self.model.zero_grad()
            
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            iteration_times.append(elapsed_ms)
            
            print(f"    Iteration {i+1}: {elapsed_ms:.2f} ms ({elapsed_ms/1000:.2f} s)")
        
        # Get peak memory
        peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        
        results = {
            'mean_ms': statistics.mean(iteration_times),
            'std_ms': statistics.stdev(iteration_times) if len(iteration_times) > 1 else 0,
            'min_ms': min(iteration_times),
            'max_ms': max(iteration_times),
            'peak_gpu_memory_mb': peak_memory_mb,
        }
        
        print(f"\n  Mean iteration time: {results['mean_ms']:.2f} ms ({results['mean_ms']/1000:.2f} s)")
        print(f"  Std: {results['std_ms']:.2f} ms")
        print(f"  Peak GPU memory: {peak_memory_mb:.0f} MB ({peak_memory_mb/1024:.2f} GB)")
        
        return results
    
    def run_pytorch_profiler(
        self,
        num_iterations: int = 5,
        output_dir: str = 'profiling_output',
    ) -> str:
        """
        Run PyTorch profiler for detailed CUDA trace
        
        Returns path to the trace file
        """
        print("\n" + "="*60)
        print("PROFILING: PyTorch Profiler (CUDA Trace)")
        print("="*60)
        
        os.makedirs(output_dir, exist_ok=True)
        
        self.model.train()
        data_iter = iter(self.train_loader)
        
        # Setup profiler
        from torch.profiler import profile, ProfilerActivity, schedule, tensorboard_trace_handler
        
        trace_path = os.path.join(output_dir, f'trace_{datetime.now().strftime("%Y%m%d_%H%M%S")}')
        
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=schedule(
                wait=1,
                warmup=2,
                active=num_iterations,
                repeat=1
            ),
            on_trace_ready=tensorboard_trace_handler(trace_path),
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
        ) as prof:
            
            for step in range(1 + 2 + num_iterations):  # wait + warmup + active
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(self.train_loader)
                    batch = next(data_iter)
                
                images = batch['images'].to(self.device)
                camera_intrinsics = batch['camera_intrinsics'].to(self.device)
                camera_extrinsics = batch['camera_extrinsics'].to(self.device)
                map_elements = {k: v.to(self.device) for k, v in batch['map_elements'].items()}
                
                predictions = self.model(images, camera_intrinsics, camera_extrinsics)
                losses = self.criterion(predictions, map_elements)
                losses['loss'].backward()
                self.model.zero_grad()
                
                prof.step()
        
        # Print key averages
        print("\n  Top 20 CUDA operations by time:")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
        
        # Save text summary
        summary_path = os.path.join(output_dir, 'profiler_summary.txt')
        with open(summary_path, 'w') as f:
            f.write("="*80 + "\n")
            f.write("PyTorch Profiler Summary\n")
            f.write("="*80 + "\n\n")
            f.write("Top operations by CUDA time:\n")
            f.write(prof.key_averages().table(sort_by="cuda_time_total", row_limit=50))
            f.write("\n\nTop operations by CPU time:\n")
            f.write(prof.key_averages().table(sort_by="cpu_time_total", row_limit=50))
        
        print(f"\n  Trace saved to: {trace_path}")
        print(f"  Summary saved to: {summary_path}")
        print(f"  View trace with: tensorboard --logdir={trace_path}")
        
        return trace_path
    
    def generate_report(
        self,
        data_loading_results: Dict,
        forward_results: Dict,
        loss_backward_results: Dict,
        full_iteration_results: Dict,
        output_path: str = 'profiling_report.md',
    ) -> str:
        """Generate a comprehensive markdown report with recommendations"""
        
        report = []
        report.append("# BEVFormer Training Profiling Report")
        report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        # System Info
        report.append("## System Information\n")
        report.append(f"- **CUDA Available**: {self.cuda_ops_status['cuda_available']}")
        if torch.cuda.is_available():
            report.append(f"- **GPU**: {torch.cuda.get_device_name(0)}")
            report.append(f"- **GPU Memory**: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB")
        report.append(f"- **Deformable Sampling CUDA**: {'ENABLED' if self.cuda_ops_status.get('deformable_sampling_cuda') else 'FALLBACK'}")
        report.append("")
        
        # Summary
        report.append("## Summary\n")
        total_time = full_iteration_results['mean_ms']
        report.append(f"- **Mean iteration time**: {total_time:.2f} ms ({total_time/1000:.2f} s)")
        report.append(f"- **Throughput**: {1000/total_time:.2f} iterations/sec")
        report.append(f"- **Peak GPU Memory**: {full_iteration_results['peak_gpu_memory_mb']:.0f} MB")
        report.append("")
        
        # Timing Breakdown
        report.append("## Timing Breakdown\n")
        report.append("### Forward Pass Components\n")
        report.append("| Component | Time (ms) | % of Forward |")
        report.append("|-----------|-----------|--------------|")
        
        forward_total = forward_results.get('total', {}).get('mean_ms', 1)
        for component in ['backbone', 'map_decoder']:
            if component in forward_results:
                time_ms = forward_results[component]['mean_ms']
                pct = (time_ms / forward_total) * 100
                report.append(f"| {component} | {time_ms:.2f} | {pct:.1f}% |")
        report.append(f"| **Total** | **{forward_total:.2f}** | **100%** |")
        report.append("")
        
        # Loss + Backward
        report.append("### Loss + Backward\n")
        report.append("| Component | Time (ms) |")
        report.append("|-----------|-----------|")
        for component in ['forward', 'loss_compute', 'backward']:
            if component in loss_backward_results:
                time_ms = loss_backward_results[component]['mean_ms']
                report.append(f"| {component} | {time_ms:.2f} |")
        report.append("")
        
        # Data Loading
        report.append("### Data Loading\n")
        report.append(f"- Mean: {data_loading_results['mean_ms']:.2f} ms")
        report.append(f"- Range: [{data_loading_results['min_ms']:.2f}, {data_loading_results['max_ms']:.2f}] ms")
        report.append("")
        
        # Bottleneck Analysis
        report.append("## Bottleneck Analysis\n")
        
        # Find the biggest bottleneck
        components = []
        if 'map_decoder' in forward_results:
            components.append(('Map Decoder', forward_results['map_decoder']['mean_ms']))
        if 'backward' in loss_backward_results:
            components.append(('Backward Pass', loss_backward_results['backward']['mean_ms']))
        components.append(('Data Loading', data_loading_results['mean_ms']))
        
        components.sort(key=lambda x: x[1], reverse=True)
        
        report.append("**Ranked by time consumption:**\n")
        for i, (name, time_ms) in enumerate(components, 1):
            pct = (time_ms / total_time) * 100
            report.append(f"{i}. **{name}**: {time_ms:.2f} ms ({pct:.1f}% of total)")
        report.append("")
        
        # Recommendations
        report.append("## Recommendations\n")
        
        data_pct = (data_loading_results['mean_ms'] / total_time) * 100 if total_time > 0 else 0
        if data_pct > 20:
            report.append("### Optimize Data Loading\n")
            report.append(f"Data loading consumes {data_pct:.1f}% of iteration time.\n")
            report.append("**Suggestions:**")
            report.append("- Increase `num_workers` (current default: 4)")
            report.append("- Use faster storage (SSD/NVMe)")
            report.append("- Pre-cache images in memory if RAM allows")
            report.append("- Consider using JPEG decoding on GPU (nvJPEG)")
            report.append("")
        
        backward_time = loss_backward_results.get('backward', {}).get('mean_ms', 0)
        backward_pct = (backward_time / total_time) * 100 if total_time > 0 else 0
        if backward_pct > 40:
            report.append("### Optimize Backward Pass\n")
            report.append(f"Backward pass consumes {backward_pct:.1f}% of iteration time.\n")
            report.append("**Suggestions:**")
            report.append("- Enable gradient checkpointing to reduce memory (trades compute for memory)")
            report.append("- Use mixed precision training (`torch.cuda.amp`)")
            report.append("- Reduce model size (fewer decoder layers, smaller embed_dim)")
            report.append("")
        
        # General Tips
        report.append("### General Optimization Tips\n")
        report.append("- **Mixed Precision**: Use `torch.cuda.amp.autocast()` for ~2x speedup")
        report.append("- **Batch Size**: Increase if GPU memory allows (better GPU utilization)")
        report.append("- **Gradient Accumulation**: If memory-limited, accumulate gradients")
        report.append("- **Compile Model**: Use `torch.compile()` (PyTorch 2.0+) for further optimization")
        report.append("")
        
        # Write report
        report_text = '\n'.join(report)
        with open(output_path, 'w') as f:
            f.write(report_text)
        
        print(f"\n  Report saved to: {output_path}")
        
        return report_text
    
    def run_full_profile(
        self,
        num_iterations: int = 10,
        output_dir: str = 'profiling_output',
        run_pytorch_profiler: bool = True,
    ) -> Dict[str, Any]:
        """
        Run complete profiling suite
        """
        print("\n" + "="*60)
        print("BEVFORMER TRAINING PROFILER")
        print("="*60)
        
        # Print CUDA ops status
        print("\nCUDA Operations Status:")
        for key, value in self.cuda_ops_status.items():
            status = "ENABLED" if value else "DISABLED/FALLBACK"
            print(f"  {key}: {status}")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Get a sample batch for component profiling
        sample_batch = next(iter(self.train_loader))
        
        # Run profiling
        data_results = self.profile_data_loading(num_batches=num_iterations)
        forward_results = self.profile_forward_components(sample_batch, num_runs=num_iterations)
        loss_backward_results = self.profile_loss_and_backward(sample_batch, num_runs=num_iterations)
        full_results = self.profile_full_iteration(num_iterations=num_iterations)
        
        # PyTorch profiler (optional)
        if run_pytorch_profiler:
            try:
                self.run_pytorch_profiler(num_iterations=5, output_dir=output_dir)
            except Exception as e:
                print(f"\n  PyTorch profiler failed: {e}")
        
        # Generate report
        report_path = os.path.join(output_dir, 'profiling_report.md')
        self.generate_report(
            data_results,
            forward_results,
            loss_backward_results,
            full_results,
            output_path=report_path,
        )
        
        # Summary
        all_results = {
            'cuda_ops_status': self.cuda_ops_status,
            'data_loading': data_results,
            'forward_components': forward_results,
            'loss_backward': loss_backward_results,
            'full_iteration': full_results,
        }
        
        # Save JSON results
        json_path = os.path.join(output_dir, 'profiling_results.json')
        with open(json_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\n  JSON results saved to: {json_path}")
        
        return all_results


def main():
    parser = argparse.ArgumentParser(description='Profile BEVFormer Training')
    
    # Data
    parser.add_argument('--train_data', type=str, required=True,
                        help='Path to training data JSON')
    
    # Model (match train.py defaults)
    parser.add_argument('--backbone', type=str, default='resnet18',
                        choices=['resnet18', 'resnet34', 'resnet50', 'resnet101'])
    parser.add_argument('--pretrained', action='store_true', default=True)
    parser.add_argument('--bev_h', type=int, default=200)
    parser.add_argument('--bev_w', type=int, default=200)
    parser.add_argument('--bev_range', type=float, default=50.0)
    parser.add_argument('--embed_dim', type=int, default=256)
    parser.add_argument('--num_queries', type=int, default=100)
    parser.add_argument('--decoder_layers', type=int, default=6)
    parser.add_argument('--num_cameras', type=int, default=11)
    
    # Data
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--image_h', type=int, default=360)
    parser.add_argument('--image_w', type=int, default=640)
    
    # Profiling
    parser.add_argument('--num_iterations', type=int, default=10,
                        help='Number of iterations to profile')
    parser.add_argument('--output_dir', type=str, default='profiling_output',
                        help='Output directory for profiling results')
    parser.add_argument('--skip_pytorch_profiler', action='store_true',
                        help='Skip PyTorch profiler (faster)')
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB")
    
    # Build model
    print("\nBuilding model...")
    model = build_bevformer_map_predictor({
        'backbone': args.backbone,
        'pretrained_backbone': args.pretrained,
        'bev_h': args.bev_h,
        'bev_w': args.bev_w,
        'bev_range': (-args.bev_range, args.bev_range),
        'embed_dim': args.embed_dim,
        'num_map_queries': args.num_queries,
        'decoder_num_layers': args.decoder_layers,
        'num_cameras': args.num_cameras,
    })
    model = model.to(device)
    model.print_model_summary()
    
    # Build dataset
    print("\nLoading dataset...")
    transform = BEVMapTransforms(
        training=True,
        image_size=(args.image_w, args.image_h),
        color_jitter=False,  # Disable for consistent profiling
        random_rotation=False,
        random_translation=False,
        camera_dropout=False,
    )
    
    dataset = BEVMapDataset(
        data_json_path=args.train_data,
        transform=transform,
        max_map_elements=args.num_queries,
        training=True,
    )
    
    train_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    
    # Build loss
    criterion = MapReconstructionLoss()
    
    # Run profiler
    profiler = TrainingProfiler(
        model=model,
        train_loader=train_loader,
        criterion=criterion,
        device=device,
    )
    
    results = profiler.run_full_profile(
        num_iterations=args.num_iterations,
        output_dir=args.output_dir,
        run_pytorch_profiler=not args.skip_pytorch_profiler,
    )
    
    print("\n" + "="*60)
    print("PROFILING COMPLETE")
    print("="*60)
    print(f"\nResults saved to: {args.output_dir}/")
    print(f"  - profiling_report.md (human-readable report)")
    print(f"  - profiling_results.json (raw data)")
    if not args.skip_pytorch_profiler:
        print(f"  - trace_* (TensorBoard trace)")


if __name__ == '__main__':
    main()
