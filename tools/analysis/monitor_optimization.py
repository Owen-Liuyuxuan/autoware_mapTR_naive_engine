"""Optimization health monitoring utilities"""

import torch
import torch.nn as nn
from typing import Dict, List
import numpy as np

def compute_optimization_metrics(
    model: nn.Module,
    loss: torch.Tensor = None,
    compute_param_stats: bool = True,
) -> Dict:
    """
    Compute optimization health indicators
    
    Args:
        model: Neural network model
        loss: Current loss value (optional)
        compute_param_stats: Whether to compute parameter statistics
    
    Returns:
        Dict with optimization metrics
    """
    metrics = {}
    
    # Gradient norm
    total_grad_norm = 0.0
    grad_norms_by_layer = {}
    num_params_with_grad = 0
    num_params_without_grad = 0
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            total_grad_norm += grad_norm ** 2
            grad_norms_by_layer[name] = grad_norm
            num_params_with_grad += 1
        else:
            num_params_without_grad += 1
    
    total_grad_norm = total_grad_norm ** 0.5
    metrics['grad_norm'] = total_grad_norm
    metrics['num_params_with_grad'] = num_params_with_grad
    metrics['num_params_without_grad'] = num_params_without_grad
    
    if compute_param_stats:
        # Parameter norm
        total_param_norm = 0.0
        param_norms_by_layer = {}
        
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            
            param_norm = param.norm().item()
            total_param_norm += param_norm ** 2
            param_norms_by_layer[name] = param_norm
        
        total_param_norm = total_param_norm ** 0.5
        metrics['param_norm'] = total_param_norm
        
        # Update ratio (gradient norm / parameter norm)
        # Should be around 1e-3 for healthy optimization
        if total_param_norm > 0:
            metrics['update_ratio'] = total_grad_norm / total_param_norm
        else:
            metrics['update_ratio'] = 0.0
        
        # Per-layer update ratios
        update_ratios_by_layer = {}
        for name in grad_norms_by_layer:
            if name in param_norms_by_layer and param_norms_by_layer[name] > 0:
                update_ratios_by_layer[name] = grad_norms_by_layer[name] / param_norms_by_layer[name]
        
        metrics['update_ratios_by_layer'] = update_ratios_by_layer
    
    # Loss value
    if loss is not None:
        metrics['loss'] = loss.item() if isinstance(loss, torch.Tensor) else loss
    
    return metrics


def check_optimization_health(metrics: Dict) -> List[str]:
    """
    Check optimization health and return warnings
    
    Args:
        metrics: Optimization metrics from compute_optimization_metrics
    
    Returns:
        List of warning messages
    """
    warnings = []
    
    # Check gradient norm
    grad_norm = metrics.get('grad_norm', 0.0)
    if grad_norm == 0.0:
        warnings.append("⚠️  Zero gradient norm - no learning will occur")
    elif grad_norm < 1e-6:
        warnings.append(f"⚠️  Very small gradient norm ({grad_norm:.2e}) - may indicate vanishing gradients")
    elif grad_norm > 1e3:
        warnings.append(f"⚠️  Very large gradient norm ({grad_norm:.2e}) - may indicate exploding gradients")
    
    # Check update ratio
    update_ratio = metrics.get('update_ratio', None)
    if update_ratio is not None:
        if update_ratio < 1e-5:
            warnings.append(f"⚠️  Very small update ratio ({update_ratio:.2e}) - learning rate may be too low")
        elif update_ratio > 1e-1:
            warnings.append(f"⚠️  Very large update ratio ({update_ratio:.2e}) - learning rate may be too high")
        elif 1e-4 <= update_ratio <= 1e-2:
            warnings.append(f"✅ Update ratio ({update_ratio:.2e}) is in healthy range")
    
    # Check for parameters without gradients
    num_without_grad = metrics.get('num_params_without_grad', 0)
    if num_without_grad > 0:
        warnings.append(f"⚠️  {num_without_grad} parameters have no gradients")
    
    return warnings


class OptimizationMonitor:
    """
    Monitor optimization health during training
    """
    
    def __init__(self, window_size: int = 100):
        """
        Args:
            window_size: Number of steps to keep in history
        """
        self.window_size = window_size
        self.history = {
            'grad_norm': [],
            'param_norm': [],
            'update_ratio': [],
            'loss': [],
        }
    
    def update(self, metrics: Dict):
        """Add new metrics to history"""
        for key in self.history.keys():
            if key in metrics:
                self.history[key].append(metrics[key])
                # Keep only last window_size entries
                if len(self.history[key]) > self.window_size:
                    self.history[key] = self.history[key][-self.window_size:]
    
    def get_statistics(self) -> Dict:
        """Compute statistics over history window"""
        stats = {}
        
        for key, values in self.history.items():
            if len(values) == 0:
                continue
            
            values_array = np.array(values)
            stats[key] = {
                'mean': float(values_array.mean()),
                'std': float(values_array.std()),
                'min': float(values_array.min()),
                'max': float(values_array.max()),
                'recent': float(values[-1]) if len(values) > 0 else 0.0,
            }
            
            # Compute trend (positive = increasing, negative = decreasing)
            if len(values) >= 10:
                recent_mean = values_array[-10:].mean()
                older_mean = values_array[:-10].mean() if len(values) > 10 else values_array.mean()
                stats[key]['trend'] = float(recent_mean - older_mean)
        
        return stats
    
    def check_health(self) -> List[str]:
        """Check optimization health based on history"""
        warnings = []
        stats = self.get_statistics()
        
        # Check gradient norm trend
        if 'grad_norm' in stats:
            if stats['grad_norm']['trend'] < -stats['grad_norm']['mean'] * 0.5:
                warnings.append("⚠️  Gradient norm is decreasing rapidly - may indicate convergence or vanishing gradients")
        
        # Check loss trend
        if 'loss' in stats and len(self.history['loss']) >= 20:
            recent_losses = self.history['loss'][-20:]
            if all(recent_losses[i] >= recent_losses[i+1] * 0.99 for i in range(len(recent_losses)-1)):
                warnings.append("⚠️  Loss is not decreasing - model may have converged or learning rate too low")
            
            # Check for loss explosion
            if recent_losses[-1] > stats['loss']['mean'] * 2.0:
                warnings.append("⚠️  Loss is increasing rapidly - possible training instability")
        
        # Check update ratio stability
        if 'update_ratio' in stats:
            if stats['update_ratio']['std'] > stats['update_ratio']['mean']:
                warnings.append("⚠️  Update ratio has high variance - training may be unstable")
        
        return warnings
    
    def print_summary(self):
        """Print summary of optimization health"""
        stats = self.get_statistics()
        
        print("\n" + "=" * 60)
        print("OPTIMIZATION HEALTH SUMMARY")
        print("=" * 60)
        
        for key, stat in stats.items():
            print(f"\n{key}:")
            print(f"  Current: {stat['recent']:.4e}")
            print(f"  Mean:    {stat['mean']:.4e} ± {stat['std']:.4e}")
            print(f"  Range:   [{stat['min']:.4e}, {stat['max']:.4e}]")
            if 'trend' in stat:
                trend_str = "↑" if stat['trend'] > 0 else "↓"
                print(f"  Trend:   {trend_str} {abs(stat['trend']):.4e}")
        
        # Print warnings
        warnings = self.check_health()
        if warnings:
            print("\n" + "-" * 60)
            print("WARNINGS:")
            for warning in warnings:
                print(f"  {warning}")
        else:
            print("\n✅ No optimization health issues detected")

