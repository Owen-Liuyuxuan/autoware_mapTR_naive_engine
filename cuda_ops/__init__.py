"""Custom CUDA operations for BEVFormer optimization"""

from .pillar_projection import fused_pillar_projection
from .deformable_sampling import fused_deformable_sampling, CUDA_AVAILABLE
from .check_cuda_ops import check_cuda_ops, print_status_report

# Multi-camera aggregation is fused into deformable_sampling
# No separate export needed

__all__ = [
    'fused_pillar_projection',
    'fused_deformable_sampling',
    'CUDA_AVAILABLE',
    'check_cuda_ops',
    'print_status_report',
]

